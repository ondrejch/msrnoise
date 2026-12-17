"""TASK-20261012-04 P0: the corrected MSRE decks c1 and c2 (checks DK1-DK5).

``reactors/MSRE-OpenMC_c1/`` (the TM-728 design values, corrections CR1-CR7)
and ``reactors/MSRE-OpenMC_c2/`` (owner decision of 2026-10-13: c1's
corrections CR2-CR7 with c0's salt exactly, at 922.039 K, and the thermal
shield mixed everywhere) are generated from the owner's deck
``reactors/MSRE-OpenMC_c0/`` by ``scripts/msre_deck_c1.py``. Every expected
value below is derived by the test author from the card's CR text, the
TM-728 facts R1-R8 quoted in the card, and c0's XML. The generator runs
only as a subprocess (DK2), and its corrections record is compared against
the decks, never used as the reference.

- DK1: the five c0 files carry the sha256 of card D1 (the orchestrator's
  list, equal to the ``ba60ff0`` blobs) and the git blob ids D1 names
  (computed here, no git), at the start and at the end of the module and
  around the regeneration.
- DK2: ``generate --variant c1`` and ``--variant c2`` into ``tmp_path``
  (never into ``reactors/``) reproduce the committed decks byte for byte
  and the corrections records of record (sha256 pinned), and leave every
  file under ``reactors/MSRE-OpenMC_c{0,1,2}`` unchanged. The committed
  decks are also pinned by sha256 (the stand-in where the generator cannot
  run). With ``MSRNOISE_MSRE_P0_FULL=1``: a second run of each variant is
  byte-identical, and ``generate`` refuses a non-empty default deck
  directory in a scratch copy of the tree.
- DK3: an element-level diff of c0 against each deck (cells, surfaces, the
  lattice, materials) equals the set the test author derives from CR1-CR6
  (69 elements per variant) with card-prescribed content (the parent
  radius 3.01625 cm, the 56635 exclusions removed and nothing else, the
  basket cells re-filled, the added surfaces only rod-tip planes and the
  pipe's inner cylinder); settings, tallies, and plots are c0's bytes; c2's
  geometry is c1's bytes; c1 and c2 differ only in the salt and the basket
  mixture. Where a record is available (regenerated, or the record of
  record under ``00runs/``), its entries equal the diff, value for value,
  and each names the correction the change belongs to.
- DK4: the test author's salt arithmetic. c1: the CR1 mol% within 1e-9
  relative, fluorine over stoichiometric 1 within 1e-12, U-235/U =
  0.291/0.831 within 1e-12, Li-7/Li and the Zr isotopics as c0's within
  1e-12, every atom fraction against an independent construction within
  1e-12, density 2.14647 g/cm3, and the card's rounded values. c2: material
  11 equals c0's element except its temperature, and its reading is card
  D4's. Both: every in-vessel temperature (11, 15, 16, 17, 18, 21, 22, 26,
  27, and the basket material) 922.039 K, ex-vessel 28-31 at 300 K; the
  basket material is the CR5 volume mixture (0.30968, 0.56102, 0.12930
  from TM-728's basket geometry, recovered within 1e-9) of the deck's own
  INOR-8, graphite, and salt, and the shield fill the CR6 50/50 mixture of
  c0's steel and water, residual within 1e-12.
- DK5: an independent CSG point locator (this module's, numpy only; it
  agrees with ``openmc.Geometry.find`` where openmc is importable) on a
  seeded sample (seed 20261012; half uniform in the model, 40% in the
  four central cylinders r <= 3.1 cm, z in [-25, 237.846] cm, and 10% in
  the downcomer and heads) plus deterministic probes at every corrected
  feature. In each deck: (a) no point in two cells of one universe and none
  in no cell; (b) outside the four cylinders above z = 0 and the shield
  fill, the material equals c0's; (c) inside them, the material is the one
  CR3-CR6 prescribe (rod layers from TM-728's inch dimensions, the
  sched-40 pipe, the basket mixture, and the head without the basket
  thimble).
  Power: on c0 the locator finds exactly the four overlap pairs of D7. The
  default sample is 20,000 points; ``MSRNOISE_MSRE_P0_FULL=1`` runs the
  card's 200,000.

What needs what: DK1, DK3 (card-derived), DK4, and DK5 need only the tree
and numpy; the atomic masses are AME2020 values as tabulated in
``openmc.data`` (checked against it where openmc is importable). DK2 and
the locator's openmc cross-check need the ``openmc`` Python package (the
repository ``.venv``; the CI venv has none, so they skip there). The
record-of-record comparison needs ``00runs/tfm_msre/2026-10-13/p0-r{1,2}``
of this checkout or of the main worktree of a linked one (or
``MSRNOISE_MSRE_P0_RECORDS`` pointing at their parent) and skips without
it.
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
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from path_probe import readable_file

ROOT = Path(__file__).resolve().parents[1]
REACTORS = ROOT/'reactors'
C0 = REACTORS/'MSRE-OpenMC_c0'
DECKS = {'c1': REACTORS/'MSRE-OpenMC_c1', 'c2': REACTORS/'MSRE-OpenMC_c2'}
VARIANTS = tuple(DECKS)
SCRIPT = ROOT/'scripts'/'msre_deck_c1.py'
RECORD_DATE_DIR = Path('00runs')/'tfm_msre'/'2026-10-13'
RECORD_DIRS = {'c1': 'p0-r1', 'c2': 'p0-r2'}
FULL = os.environ.get('MSRNOISE_MSRE_P0_FULL') == '1'
HAVE_OPENMC = importlib.util.find_spec('openmc') is not None

full = pytest.mark.skipif(not FULL, reason='MSRNOISE_MSRE_P0_FULL=1: the second '
                          'regeneration and the refusal of a non-empty deck directory')
needs_openmc = pytest.mark.skipif(not HAVE_OPENMC, reason='the openmc Python package '
                                  'is not importable (the generator and the cross-check '
                                  'need it)')

DECK_FILES = ('geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml', 'plots.xml')
COPIED = ('settings.xml', 'tallies.xml', 'plots.xml')            # CR7

# Card D1 (the orchestrator's list msre_sha256.txt; equal to the ba60ff0
# blobs) and the git blob ids D1 names (12-digit prefixes).
C0_SHA256 = {
    'geometry.xml': 'dc817ac08b2871b601b1fff4ba00d1ec915c2b3dd11987cdc352e389554c7799',
    'materials.xml': '347ba6195ab6a19415ef2b4b5d49393d3be324240ef4d767794cd5bf0ee72114',
    'plots.xml': '01bf0ff8d8c16879728081b99b94dbc5a3e8cfd7e72e531d6842e72c838bde72',
    'settings.xml': '46244e33c59b9fb44563726a344a63adcf1b7408cdcca9bd8b67407bd04753d8',
    'tallies.xml': 'c5253ec838a9854c1ec83093b057623a73cb1d2d031eaeee88abf1e3a048adf1',
}
C0_GIT_BLOB = {'geometry.xml': 'e036da811827', 'materials.xml': '0eaa60506dd4',
               'plots.xml': '7ab555b9f1b2', 'settings.xml': 'cd0f790772a3',
               'tallies.xml': '9ad47d569272'}
# The committed decks (b466266, 87def00): c1 geometry da785618 and materials
# ef45aba3 (card execution record), c2 materials fcd663ab, c2 geometry = c1's.
DECK_SHA256 = {
    'c1': {'geometry.xml': 'da7856185cd9fed09bae01501087630d6ef19a74f8fed99adfc76a39ec80cefe',
           'materials.xml': 'ef45aba3d6526d9cd4df7ab541079c3d8e1c539624e68ed05bbb91e9a090ef8f'},
    'c2': {'geometry.xml': 'da7856185cd9fed09bae01501087630d6ef19a74f8fed99adfc76a39ec80cefe',
           'materials.xml': 'fcd663ab63b985a2e07de040b4392cf3d27fc9d4cc5f2dac0722fd7d1f2d9518'},
}
for _v in DECK_SHA256:
    DECK_SHA256[_v].update({n: C0_SHA256[n] for n in COPIED})
# corrections.json of record (00runs/tfm_msre/2026-10-13/p0-r1 and p0-r2;
# p0-r2's 968e3ece is in the card's execution record).
RECORD_SHA256 = {'c1': '461f27fbef6f36e862b99f470aa1968a87a25b4b6db9222599413ccdbe127788',
                 'c2': '968e3ecee22a07a9196eaab5b1f5b4c2de531343d646562167fd15c69079cfd7'}

INCH = 2.54
# ---- materials (card D3, CR1-CR6)
SALT, GRAPHITE, INOR8, INCONEL, GAS, POISON, HELIUM = 11, 15, 16, 17, 18, 21, 22
CAN, VESSEL, STEEL, SHIELD = 26, 27, 30, 31
IN_VESSEL = (11, 15, 16, 17, 18, 21, 22, 26, 27)                   # CR2
EX_VESSEL = (28, 29, 30, 31)
T_IN_VESSEL = '922.039'                 # 1200 F = 922.0389 K (TM-728 Tables 2.1, 5.4)
T_EX_VESSEL = '300'
# CR1 from TM-728: carrier 65 : 29.1 : 5 (Table 2.1, UF4 0.9) rescaled to UF4
# at the initial-critical 0.831 mol% (Table 5.4), U-235 0.291 mol%.
UF4_TABLE21, UF4_CRIT, U235_CRIT = 0.9, 0.831, 0.291
CARRIER = (('LiF', 65.0), ('BeF2', 29.1), ('ZrF4', 5.0))
SALT_DENSITY_C1 = '2.14647'             # 134 lb/ft3 (Table 2.1)
ZR = ('Zr90', 'Zr91', 'Zr92', 'Zr94', 'Zr96')
# CR5 basket volume fractions from TM-728 pp. 80-83 (R6): in a 1-in-radius
# position, 12 INOR-8 rods of 0.250 in, 15 graphite bars 0.250 x 0.470 in,
# three 1/32-in walls each an outer 120-degree arc plus two radii.
_POSITION_AREA = math.pi * 1.0**2
BASKET_FRACTIONS = {
    'inor8': (12 * math.pi * 0.125**2 + 3 * (2 * math.pi / 3 + 2 * 1.0) / 32) / _POSITION_AREA,
    'graphite': 15 * 0.250 * 0.470 / _POSITION_AREA,
}
BASKET_FRACTIONS['salt'] = 1.0 - BASKET_FRACTIONS['inor8'] - BASKET_FRACTIONS['graphite']
BASKET_CARD = {'inor8': 0.30968, 'graphite': 0.56102, 'salt': 0.12930}
# Avogadro (exact SI) and AME2020 atomic masses as tabulated in openmc.data
# (natural carbon C0 is openmc's abundance-weighted value).
AVOGADRO = 6.02214076e23
ATOMIC_MASS = {
    'H1': 1.007825031898, 'H2': 2.014101777844, 'Li6': 6.01512288742, 'Li7': 7.01600343426,
    'Be9': 9.012183062, 'B10': 10.012936862, 'B11': 11.009305166, 'C0': 12.011115164865895,
    'N14': 14.00307400425, 'N15': 15.00010889827, 'O16': 15.99491461926,
    'O17': 16.99913175595, 'F19': 18.99840316207, 'Al27': 26.981538408,
    'Si28': 27.97692653442, 'Si29': 28.97649466434, 'Si30': 29.973770137,
    'P31': 30.97376199768, 'S32': 31.97207117354, 'S33': 32.97145890862, 'S34': 33.967867011,
    'S36': 35.967080692, 'Ti46': 45.952626356, 'Ti47': 46.951757491, 'Ti48': 47.947940677,
    'Ti49': 48.947864391, 'Ti50': 49.944785622, 'Cr50': 49.946042209, 'Cr52': 51.940504714,
    'Cr53': 52.940646304, 'Cr54': 53.938877359, 'Mn55': 54.93804304, 'Fe54': 53.939608189,
    'Fe56': 55.934935537, 'Fe57': 56.93539195, 'Fe58': 57.933273575,
    'Co59': 58.933193523999996, 'Ni58': 57.93534165, 'Ni60': 59.930785129,
    'Ni61': 60.931054819, 'Ni62': 61.928344753, 'Ni64': 63.927966228, 'Cu63': 62.929597119,
    'Cu65': 64.927789476, 'Zr90': 89.904698755, 'Zr91': 90.905640205, 'Zr92': 91.905035336,
    'Zr94': 93.906312523, 'Zr96': 95.908277615, 'Mo92': 91.906807153, 'Mo94': 93.905083586,
    'Mo95': 94.905837436, 'Mo96': 95.90467477, 'Mo97': 96.906016903, 'Mo98': 97.905403609,
    'Mo100': 99.907467982, 'W180': 179.946713304, 'W182': 181.948205636,
    'W183': 182.950224416, 'W184': 183.95093318, 'W186': 185.95436514,
    'U234': 234.040950296, 'U235': 235.043928117, 'U236': 236.04556613,
    'U238': 238.050786936,
}

# ---- geometry (card D5-D8, CR3-CR5; ids read from c0 and checked below)
LATTICE_TOP, THIMBLE_TOP = 170.027, 237.846          # surfaces 2 and 56614
ROD_TIP = 203.9365                                   # Q17 default, all three rods
POISON_LENGTH = 59.36 * INCH                         # 150.7744 cm (card: 150.774)
# rod column from the axis outwards (TM-728 Table 5.4, R2): inside the
# 0.790-in element bore thimble gas; 0.020-in Inconel cladding; helium gap
# to the 0.84-in poison bore; poison to 1.08 in; helium to the outer
# cladding; outer cladding to 1.140 in. Materials as c0's rod layers.
ROD_LAYERS = ((0.790 / 2 * INCH, (0.790 / 2 + 0.020) * INCH, INCONEL),
              ((0.790 / 2 + 0.020) * INCH, 0.84 / 2 * INCH, HELIUM),
              (0.84 / 2 * INCH, 1.08 / 2 * INCH, POISON),
              (1.08 / 2 * INCH, (1.140 / 2 - 0.020) * INCH, HELIUM),
              ((1.140 / 2 - 0.020) * INCH, 1.140 / 2 * INCH, INCONEL))
ROD_BORE = 0.790 / 2 * INCH
PIPE_IN, PIPE_OUT = 2.067 / 2 * INCH, 2.375 / 2 * INCH   # NPS 2 sched 40 (CR4, R4)
C0_THIMBLE_R = 2.54                                      # c0's above-core clip (D8)
CYL_R, CYL_Z = 3.1, (-25.0, THIMBLE_TOP)                 # DK5 central cylinders
EDGE = 1e-6                                              # cm, skip prescription edges
# position -> (center, above-core universe, parent cell, parent cylinder,
# in-core lattice universe)
POSITIONS = {'rod1': ((5.08, 5.08), 1336, 4289, 56618, 611),
             'basket': ((5.08, -5.08), 1337, 4299, 56635, 729),       # Q18 default
             'rod2': ((-5.08, -5.08), 1338, 4309, 56652, 724),
             'rod3': ((-5.08, 5.08), 1339, 4319, 56669, 606)}
RODS = ('rod1', 'rod2', 'rod3')
OVERLAP_CELL = {1336: 5000, 1337: 5001, 1338: 5002, 1339: 5003}       # D7
D7_PAIRS = {(1336, frozenset({5000, 4283})), (1337, frozenset({5001, 4293})),
            (1338, frozenset({5002, 4303})), (1339, frozenset({5003, 4313}))}
# c0's rod universes in file order hold: bore gas, Inconel, helium, [the
# overlapping gas], poison, helium, Inconel, gas to 2.54 cm, INOR-8 2.54-2.7051
# cm and INOR-8 beyond. CR3 bounds the five layer cells in z and gives the
# gas cell the rest, CR4 moves the first INOR-8 cell's inner radius to the
# pipe's 2.62509 cm; the bore gas and the outer INOR-8 cell are unchanged.
ROD_CELLS_C0 = {1336: (4280, 4281, 4282, 5000, 4283, 4284, 4285, 4286, 4287, 4288),
                1338: (4300, 5002, 4301, 4302, 4303, 4304, 4305, 4306, 4307, 4308),
                1339: (5003, 4310, 4311, 4312, 4313, 4314, 4315, 4316, 4317, 4318)}
ROD_CELL_MATERIALS = {4280: GAS, 4281: INCONEL, 4282: HELIUM, 4283: POISON, 4284: HELIUM,
                      4285: INCONEL, 4286: GAS, 4287: INOR8, 4288: INOR8}
ROD_CHANGED = {1336: (4281, 4282, 4283, 4284, 4285, 4286, 4287),
               1338: (4301, 4302, 4303, 4304, 4305, 4306, 4307),
               1339: (4311, 4312, 4313, 4314, 4315, 4316, 4317)}
EXCLUSION_CELLS = (4320, 4322, 4324)                    # head salt, vessel head, air
EXCLUSION_TERMS = (' (-2 | 56614 | 56635)', ' | (2 -56614 -56635)')
MODEL_R, MODEL_Z = 156.21, (-89.814, 291.186)           # vacuum boundaries (D5)
DK5_SEED, DK5_FULL_N, DK5_CI_N = 20261012, 200_000, 20_000


# =========================================================================
# helpers: hashes, XML canonical forms, element diff
# =========================================================================

def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git_blob(path: Path) -> str:
    data = Path(path).read_bytes()
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@lru_cache(maxsize=None)
def _records_root() -> Path | None:
    """The directory holding the records of record p0-r1 and p0-r2:
    MSRNOISE_MSRE_P0_RECORDS if set, else 00runs/tfm_msre/2026-10-13 of this
    checkout or of the main worktree of a linked one (git rev-parse
    --git-common-dir, run without any GIT_* variable); None if absent."""
    if os.environ.get('MSRNOISE_MSRE_P0_RECORDS'):
        cands = [Path(os.environ['MSRNOISE_MSRE_P0_RECORDS'])]
    else:
        cands = [ROOT/RECORD_DATE_DIR]
        try:
            p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                               capture_output=True, text=True, timeout=30, env=_clean_env())
            if p.returncode == 0:
                common = Path(p.stdout.strip())
                main = (common if common.is_absolute() else ROOT/common).resolve().parent
                cands.append(main/RECORD_DATE_DIR)
        except (OSError, subprocess.SubprocessError):
            pass
    for c in cands:
        if any(readable_file(c/d/'corrections.json') for d in RECORD_DIRS.values()):
            return c
    return None


def _snapshot() -> dict:
    out = {'entries': sorted(p.name for p in REACTORS.iterdir())}
    for deck in (C0, *DECKS.values()):
        for p in sorted(deck.rglob('*')):
            out[str(p.relative_to(ROOT))] = _sha256(p) if p.is_file() else 'dir'
    return out


def _lattice_canon(el) -> dict:
    out = dict(el.attrib)
    for child in el:
        out[child.tag] = ' '.join((child.text or '').split())
    return out


def _material_canon(el) -> dict:
    out = dict(el.attrib)
    density = el.find('density')
    out['density'] = None if density is None else dict(density.attrib)
    out['nuclides'] = [[n.get('name'), 'ao' if 'ao' in n.attrib else 'wo',
                        n.get('ao', n.get('wo'))] for n in el.findall('nuclide')]
    out['sab'] = [dict(s.attrib) for s in el.findall('sab')]
    out['other'] = sorted({c.tag for c in el} - {'density', 'nuclide', 'sab'})
    return out


@lru_cache(maxsize=None)
def _elements_cached(deck: str) -> dict:
    deck = Path(deck)
    out = {}
    geo = ET.parse(deck/'geometry.xml').getroot()
    for el in geo:
        kind = el.tag
        assert kind in ('cell', 'surface', 'lattice'), kind
        key = (kind, int(el.get('id')))
        assert key not in out, f'duplicate {key}'
        out[key] = _lattice_canon(el) if kind == 'lattice' else dict(el.attrib)
    for el in ET.parse(deck/'materials.xml').getroot():
        assert el.tag == 'material', el.tag
        key = ('material', int(el.get('id')))
        assert key not in out, f'duplicate {key}'
        out[key] = _material_canon(el)
    return out


def _elements(deck: Path) -> dict:
    return _elements_cached(str(deck))


def _diff(a: dict, b: dict) -> dict:
    """(kind, id) -> (action, frozenset of changed fields) between two
    element maps; fields are attribute or child names."""
    out = {}
    for key in a.keys() | b.keys():
        if key not in b:
            out[key] = ('removed', frozenset())
        elif key not in a:
            out[key] = ('added', frozenset())
        else:
            fields = frozenset(f for f in a[key].keys() | b[key].keys()
                               if a[key].get(f) != b[key].get(f))
            if fields:
                out[key] = ('changed', fields)
    return out


def _region_surfaces(region: str | None) -> set[int]:
    return {abs(int(t)) for t in re.findall(r'[+-]?\d+', region or '')}


def _materials(deck: Path) -> dict:
    return {k[1]: v for k, v in _elements(deck).items() if k[0] == 'material'}


def _basket_id(variant: str) -> int:
    added = set(_materials(DECKS[variant])) - set(_materials(C0))
    assert len(added) == 1, f'{variant}: added materials {sorted(added)}'
    return added.pop()


# =========================================================================
# helpers: salt arithmetic and atom densities
# =========================================================================

def _ao(mat: dict) -> dict:
    kinds = {k for _, k, _ in mat['nuclides']}
    assert kinds == {'ao'}, kinds
    return {n: float(v) for n, _, v in mat['nuclides']}


def _salt_reading(mat: dict) -> dict:
    ao = _ao(mat)
    li = ao.get('Li6', 0.0) + ao.get('Li7', 0.0)
    be = ao.get('Be9', 0.0)
    zr = sum(ao.get(n, 0.0) for n in ZR)
    u = sum(ao.get(n, 0.0) for n in ('U234', 'U235', 'U236', 'U238'))
    cations = li + be + zr + u
    return {'mol': {'LiF': 100 * li / cations, 'BeF2': 100 * be / cations,
                    'ZrF4': 100 * zr / cations, 'UF4': 100 * u / cations},
            'f_ratio': ao['F19'] / (li + 2 * be + 4 * zr + 4 * u),
            'u235_u': ao['U235'] / u, 'li7_li': ao['Li7'] / li, 'li6_li': ao['Li6'] / li,
            'zr': {n: ao[n] / zr for n in ZR}, 'sum': sum(ao.values())}


def _cr1_atom_fractions(c0_salt: dict) -> dict:
    """CR1's salt built from the card: formula units per 100 mol, Li-7/Li
    and the Zr isotopics from c0, U-235/U = 0.291/0.831, F stoichiometric."""
    reading0 = _salt_reading(c0_salt)
    scale = (100.0 - UF4_CRIT) / (100.0 - UF4_TABLE21)
    li, be, zr = (m * scale for _, m in CARRIER)
    u = UF4_CRIT
    atoms = {'Li7': li * reading0['li7_li'], 'Li6': li * reading0['li6_li'],
             'Be9': be, 'F19': li + 2 * be + 4 * zr + 4 * u,
             'U235': U235_CRIT, 'U238': u - U235_CRIT}
    atoms.update({n: zr * f for n, f in reading0['zr'].items()})
    total = sum(atoms.values())
    return {n: v / total for n, v in atoms.items()}


def _atom_densities(mat: dict) -> dict:
    """nuclide -> atom/(b cm), the OpenMC density conventions (sum,
    atom/b-cm, and g/cm3 with ao or wo fractions)."""
    units = mat['density']['units']
    kinds = {k for _, k, _ in mat['nuclides']}
    assert len(kinds) == 1, kinds
    kind = kinds.pop()
    vals = {n: float(v) for n, _, v in mat['nuclides']}
    if units == 'sum':
        assert kind == 'ao'
        return vals
    value = float(mat['density']['value'])
    total = sum(vals.values())
    if units == 'atom/b-cm':
        assert kind == 'ao'
        return {n: value * v / total for n, v in vals.items()}
    assert units in ('g/cm3', 'g/cc'), units
    if kind == 'ao':
        mean_mass = sum(v * ATOMIC_MASS[n] for n, v in vals.items()) / total
        n_total = value * AVOGADRO / mean_mass * 1e-24
        return {n: n_total * v / total for n, v in vals.items()}
    return {n: value * AVOGADRO * (v / total) / ATOMIC_MASS[n] * 1e-24 for n, v in vals.items()}


def _mixture_fit(target: dict, parts: list[dict]) -> tuple[np.ndarray, float]:
    """Least-squares volume fractions f with target = sum_m f_m parts_m (atom
    densities, one row per nuclide) and the residual max|.| over max|target|."""
    names = sorted(set(target).union(*parts))
    A = np.array([[p.get(n, 0.0) for p in parts] for n in names])
    b = np.array([target.get(n, 0.0) for n in names])
    f, *_ = np.linalg.lstsq(A, b, rcond=None)
    return f, float(np.abs(A @ f - b).max() / np.abs(b).max())


# =========================================================================
# DK5: an independent CSG point locator on the OpenMC XML
# =========================================================================

_TOKEN = re.compile(r'\(|\)|\||~|[+-]?\d+')


def parse_region(text: str):
    """OpenMC region grammar: complement binds tightest, then intersection
    (juxtaposition), then union. Nodes: ('h', id, positive), ('and', ...),
    ('or', ...), ('not', node)."""
    tokens = _TOKEN.findall(text)
    if ''.join(tokens) != ''.join(text.split()):
        raise ValueError(f'unparsable region {text!r}')
    pos = [0]

    def peek():
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def take():
        if pos[0] >= len(tokens):
            raise ValueError(f'unexpected end of region {text!r}')
        pos[0] += 1
        return tokens[pos[0] - 1]

    def union():
        nodes = [inter()]
        while peek() == '|':
            take()
            nodes.append(inter())
        return nodes[0] if len(nodes) == 1 else ('or', tuple(nodes))

    def inter():
        nodes = [factor()]
        while peek() not in (None, '|', ')'):
            nodes.append(factor())
        return nodes[0] if len(nodes) == 1 else ('and', tuple(nodes))

    def factor():
        t = take()
        if t == '~':
            return ('not', factor())
        if t == '(':
            node = union()
            if take() != ')':
                raise ValueError(f'unbalanced parenthesis in {text!r}')
            return node
        if t in (')', '|') or int(t) == 0:
            raise ValueError(f'unexpected {t!r} in {text!r}')
        return ('h', abs(int(t)), int(t) > 0)

    node = union()
    if peek() is not None:
        raise ValueError(f'trailing tokens in {text!r}')
    return node


def surface_values(kind: str, c: np.ndarray, X: np.ndarray) -> np.ndarray:
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    if kind == 'x-plane':
        return x - c[0]
    if kind == 'y-plane':
        return y - c[0]
    if kind == 'z-plane':
        return z - c[0]
    if kind == 'plane':
        return c[0] * x + c[1] * y + c[2] * z - c[3]
    if kind == 'z-cylinder':
        return (x - c[0])**2 + (y - c[1])**2 - c[2]**2
    if kind == 'sphere':
        return (x - c[0])**2 + (y - c[1])**2 + (z - c[2])**2 - c[3]**2
    if kind == 'quadric':
        a, b, cc, d, e, f, g, h, j, k = c
        return (a * x * x + b * y * y + cc * z * z + d * x * y + e * y * z + f * x * z
                + g * x + h * y + j * z + k)
    if kind == 'z-torus':
        x0, y0, z0, a, b, cc = c
        return ((z - z0)**2 / b**2
                + (np.sqrt((x - x0)**2 + (y - y0)**2) - a)**2 / cc**2 - 1.0)
    raise ValueError(f'surface type {kind!r} not supported')


class CSG:
    """Point location on an OpenMC geometry.xml: every cell of a universe is
    tested (so overlaps and holes are seen), the first in file order is
    followed (OpenMC's rule), and universes are entered with the cell's
    translation and the lattice with element-centered coordinates (rows
    listed from the highest y)."""

    def __init__(self, geometry_xml: Path, surface_override: dict | None = None):
        root = ET.parse(geometry_xml).getroot()
        self.surfaces = {}
        for s in root.findall('surface'):
            self.surfaces[int(s.get('id'))] = (
                s.get('type'), np.array([float(v) for v in s.get('coeffs').split()]))
        for sid, (kind, coeffs) in (surface_override or {}).items():
            assert sid in self.surfaces
            self.surfaces[sid] = (kind, np.asarray(coeffs, float))
        self.universes = defaultdict(list)
        self.cells = {}
        for e in root.findall('cell'):
            cid = int(e.get('id'))
            assert cid not in self.cells, cid
            assert e.get('rotation') is None, cid
            mat, fill = e.get('material'), e.get('fill')
            assert (mat is None) != (fill is None), cid
            translation = e.get('translation')
            cell = {'id': cid, 'universe': int(e.get('universe', 0)),
                    'material': None if mat is None else (-2 if mat == 'void' else int(mat)),
                    'fill': None if fill is None else int(fill),
                    'ast': None if e.get('region') is None else parse_region(e.get('region')),
                    'translation': None if translation is None else
                    np.array([float(v) for v in translation.split()])}
            self.cells[cid] = cell
            self.universes[cell['universe']].append(cell)
        self.lattices = {}
        for e in root.findall('lattice'):
            nx, ny = (int(v) for v in e.find('dimension').text.split())
            outer = e.find('outer')
            self.lattices[int(e.get('id'))] = {
                'shape': (nx, ny),
                'pitch': [float(v) for v in e.find('pitch').text.split()],
                'lower_left': [float(v) for v in e.find('lower_left').text.split()],
                'rows': np.array([int(v) for v in e.find('universes').text.split()]
                                 ).reshape(ny, nx),
                'outer': None if outer is None else int(outer.text)}
        assert not set(self.lattices) & set(self.universes)
        used = {c['fill'] for c in self.cells.values() if c['fill'] is not None}
        for lat in self.lattices.values():
            used |= {int(v) for v in lat['rows'].ravel()}
            used |= {lat['outer']} - {None}
        assert not used - set(self.universes) - set(self.lattices), 'undefined fill'
        roots = set(self.universes) - used
        assert len(roots) == 1, roots
        self.root = roots.pop()

    def lattice_universe(self, lid: int, x: float, y: float) -> int:
        lat = self.lattices[lid]
        (nx, ny), (px, py), (lx, ly) = lat['shape'], lat['pitch'], lat['lower_left']
        ix, iy = math.floor((x - lx) / px), math.floor((y - ly) / py)
        return int(lat['rows'][ny - 1 - iy, ix])

    def _eval(self, node, X, cache):
        op = node[0]
        if op == 'h':
            v = cache.get(node[1])
            if v is None:
                kind, c = self.surfaces[node[1]]
                v = cache[node[1]] = surface_values(kind, c, X)
            return v >= 0.0 if node[2] else v < 0.0
        if op == 'not':
            return ~self._eval(node[1], X, cache)
        parts = (self._eval(sub, X, cache) for sub in node[1])
        out = next(parts)
        for p in parts:
            out = (out & p) if op == 'and' else (out | p)
        return out

    def locate(self, points) -> dict:
        P = np.asarray(points, float)
        n = len(P)
        material = np.full(n, -1, dtype=np.int64)
        cell_id = np.full(n, -1, dtype=np.int64)
        overlap, hole = np.zeros(n, bool), np.zeros(n, bool)
        overlaps, holes = Counter(), Counter()
        stack = [(self.root, np.arange(n), P)]
        while stack:
            u, idx, X = stack.pop()
            cells = self.universes[u]
            cache = {}
            M = np.empty((len(cells), len(idx)), bool)
            for i, c in enumerate(cells):
                M[i] = True if c['ast'] is None else self._eval(c['ast'], X, cache)
            count = M.sum(axis=0)
            many, none = count > 1, count == 0
            if many.any():
                overlap[idx[many]] = True
                for j in np.nonzero(many)[0]:
                    overlaps[(u, frozenset(cells[i]['id'] for i in np.nonzero(M[:, j])[0]))] += 1
            if none.any():
                hole[idx[none]] = True
                holes[u] += int(none.sum())
            first = np.argmax(M, axis=0)
            for i, c in enumerate(cells):
                sel = ~none & (first == i)
                if not sel.any():
                    continue
                sub, Xs = idx[sel], X[sel]
                if c['translation'] is not None:
                    Xs = Xs - c['translation']
                if c['material'] is not None:
                    material[sub], cell_id[sub] = c['material'], c['id']
                elif c['fill'] in self.lattices:
                    self._enter_lattice(stack, self.lattices[c['fill']], sub, Xs)
                else:
                    stack.append((c['fill'], sub, Xs))
        return {'material': material, 'cell': cell_id, 'overlap': overlap, 'hole': hole,
                'overlaps': overlaps, 'holes': holes}

    @staticmethod
    def _enter_lattice(stack, lat, idx, X):
        (nx, ny), (px, py), (lx, ly) = lat['shape'], lat['pitch'], lat['lower_left']
        ix = np.floor((X[:, 0] - lx) / px).astype(np.int64)
        iy = np.floor((X[:, 1] - ly) / py).astype(np.int64)
        local = X.copy()
        local[:, 0] -= lx + (ix + 0.5) * px
        local[:, 1] -= ly + (iy + 0.5) * py
        inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        if (~inside).any():
            assert lat['outer'] is not None
            stack.append((lat['outer'], idx[~inside], local[~inside]))
        key = np.where(inside, iy * nx + ix, -1)
        for k in np.unique(key[inside]):
            sel = key == k
            j, i = divmod(int(k), nx)
            stack.append((int(lat['rows'][ny - 1 - j, i]), idx[sel], local[sel]))


@lru_cache(maxsize=None)
def _csg(name: str) -> CSG:
    """c0, c1, c2, or 'c0-open' (c0 without the basket thimble: cylinder
    56635 of radius 0, so cell 4299 is never entered and its exclusion
    terms always hold)."""
    if name == 'c0-open':
        x0, y0, _ = (float(v) for v in _elements(C0)[('surface', 56635)]['coeffs'].split())
        return CSG(C0/'geometry.xml', {56635: ('z-cylinder', (x0, y0, 0.0))})
    return CSG((C0 if name == 'c0' else DECKS[name])/'geometry.xml')


def _cylinder_points(rng, n, center, radius, z_range):
    r = radius * np.sqrt(rng.random(n))
    t = 2 * np.pi * rng.random(n)
    z = rng.uniform(*z_range, n)
    return np.column_stack([center[0] + r * np.cos(t), center[1] + r * np.sin(t), z])


def dk5_sample(n_total: int, seed: int = DK5_SEED) -> np.ndarray:
    """Half uniform in the model, 40% in the four central cylinders, and
    10% in the downcomer and both heads (card DK5 proportions)."""
    rng = np.random.default_rng(seed)
    n_model, n_cyl = n_total // 2, (2 * n_total) // 5 // 4
    n_head = n_total - n_model - 4 * n_cyl
    k = n_head // 3
    blocks = [_cylinder_points(rng, n_model, (0.0, 0.0), MODEL_R, MODEL_Z)]
    for center, *_ in POSITIONS.values():
        blocks.append(_cylinder_points(rng, n_cyl, center, CYL_R, CYL_Z))
    r = np.sqrt(rng.uniform(71.12**2, 73.66**2, k))
    t = 2 * np.pi * rng.random(k)
    blocks.append(np.column_stack([r * np.cos(t), r * np.sin(t),
                                   rng.uniform(0.0, LATTICE_TOP, k)]))
    blocks.append(_cylinder_points(rng, k, (0.0, 0.0), 73.66, (-25.0, 0.0)))
    blocks.append(_cylinder_points(rng, n_head - 2 * k, (0.0, 0.0), 73.66, (LATTICE_TOP, 195.0)))
    out = np.vstack(blocks)
    assert len(out) == n_total
    return out


def dk5_probes() -> np.ndarray:
    """Deterministic points at every corrected feature, away from every
    prescription edge (layer midpoints, both sides of the rod tip, the pipe
    and its outer clip, the basket inside and outside 2.54 cm, and the
    head above the basket) and at features outside them."""
    pts = []
    angles = (0.3, 2.4, 4.5)

    def ring(center, radii, zs):
        for z in zs:
            for r in radii:
                for a in angles:
                    pts.append((center[0] + r * math.cos(a), center[1] + r * math.sin(a), z))

    for name, (center, *_) in POSITIONS.items():
        if name == 'basket':
            ring(center, (0.5, 1.5, 2.45, 2.5, 2.6, 2.9), (3.0, 6.0, 7.0, 80.0, 169.0))
            ring(center, (0.5, 1.2, 2.0, 2.58, 2.9, 3.05),
                 (171.0, 180.0, 190.0, 195.3, 197.0, 210.0, 237.0))
        else:
            ring(center, (0.5, 1.03, 1.06, 1.2, 1.385, 1.42, 2.0, 2.58, 2.66, 2.9, 3.05),
                 (171.0, 185.0, 195.3, 203.9, 203.97, 220.0, 237.0))
            ring(center, (1.0, 2.45, 2.8), (3.0, 60.0, 169.0))
        ring(center, (1.0, 2.9), (-10.0,))
    for a in (0.2, 1.8, 3.3, 5.0):
        c, s = math.cos(a), math.sin(a)
        for r, z in ((72.39, 85.0), (72.39, 5.0), (70.3, 50.0), (70.8, 50.0), (75.0, 50.0),
                     (138.0, 0.0), (138.0, 150.0), (30.0, 185.0), (30.0, -15.0),
                     (50.0, 270.0), (110.0, 245.0), (90.0, 100.0)):
            pts.append((r * c, r * s, z))
    return np.array(pts)


def dk5_prescription(P: np.ndarray, c0_mat: np.ndarray, c0_open: np.ndarray, basket: int):
    """Expected material, the corrected-region mask (the four cylinders
    above z = 0 and the shield fill) and the edge mask (points within EDGE
    of a prescription boundary, not judged)."""
    expected = c0_mat.copy()
    corrected = c0_mat == SHIELD
    edge = np.zeros(len(P), bool)
    category = np.where(corrected, 'shield fill', 'unchanged').astype(object)
    x, y, z = P[:, 0], P[:, 1], P[:, 2]

    def near(v, values):
        return np.any([np.abs(v - w) < EDGE for w in values], axis=0)

    for name, (center, *_) in POSITIONS.items():
        r = np.hypot(x - center[0], y - center[1])
        cyl = (r <= CYL_R) & (z >= 0.0) & (z <= THIMBLE_TOP)
        corrected |= cyl
        edge |= cyl & near(z, (0.0, LATTICE_TOP, THIMBLE_TOP))
        incore, above = cyl & (z < LATTICE_TOP), cyl & (z > LATTICE_TOP)
        if name == 'basket':
            inside = incore & (r < C0_THIMBLE_R)
            expected[inside] = basket
            category[inside] = 'basket in core'
            category[incore & ~inside] = 'basket position, outside 2.54 cm'
            edge |= incore & near(r, (C0_THIMBLE_R,))
            expected[above] = c0_open[above]
            category[above] = 'above the basket position (head without thimble)'
            continue
        category[incore] = f'{name} in core (unchanged)'
        span = (z > ROD_TIP) & (z < min(ROD_TIP + POISON_LENGTH, THIMBLE_TOP))
        edge |= above & near(z, (ROD_TIP,))
        edge |= above & near(r, (ROD_BORE, *(lay[1] for lay in ROD_LAYERS), PIPE_IN, PIPE_OUT))
        m = above & (r < ROD_BORE)
        expected[m], category[m] = GAS, f'{name} bore gas'
        for lo, hi, mat in ROD_LAYERS:
            m = above & (r > lo) & (r < hi)
            expected[m & span], category[m & span] = mat, f'{name} rod layer {mat}'
            expected[m & ~span], category[m & ~span] = GAS, f'{name} gas below the tip'
        m = above & (r > ROD_LAYERS[-1][1]) & (r < PIPE_IN)
        expected[m], category[m] = GAS, f'{name} thimble gas'
        m = above & (r > PIPE_IN) & (r < PIPE_OUT)
        expected[m], category[m] = INOR8, f'{name} sched-40 pipe'
        category[above & (r > PIPE_OUT)] = f'{name} outside the pipe (unchanged)'
    return expected, corrected, edge, category


@lru_cache(maxsize=None)
def _dk5_points(n: int) -> np.ndarray:
    return np.vstack([dk5_sample(n), dk5_probes()])


@lru_cache(maxsize=None)
def _dk5_located(name: str, n: int) -> dict:
    return _csg(name).locate(_dk5_points(n))


DK5_N = DK5_FULL_N if FULL else DK5_CI_N


# =========================================================================
# DK1
# =========================================================================

def test_dk1_c0_is_the_deck_of_record():
    """DK1: c0's five files, byte for byte (sha256 and git blob id of D1),
    and nothing else in the directory."""
    assert sorted(p.name for p in C0.iterdir()) == sorted(DECK_FILES)
    for name in DECK_FILES:
        assert _sha256(C0/name) == C0_SHA256[name], name
        assert _git_blob(C0/name).startswith(C0_GIT_BLOB[name]), name


@pytest.mark.parametrize('variant', VARIANTS)
def test_dk1_decks_hold_the_five_files(variant):
    """Each corrected deck holds exactly c0's five file names."""
    assert sorted(p.name for p in DECKS[variant].iterdir()) == sorted(DECK_FILES)


# =========================================================================
# DK2
# =========================================================================

def _generate(variant: str, out: Path, record: Path, cwd: Path, script: Path = SCRIPT,
              extra: tuple = ()) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, str(script), 'generate', '--variant', variant, *extra,
         *(('--out', str(out)) if out is not None else ()), '--record-dir', str(record)],
        cwd=cwd, env=_clean_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _run_both(base: Path) -> dict:
    base.mkdir(parents=True, exist_ok=True)
    procs = {v: _generate(v, base/v/'deck', base/v/'record', base) for v in VARIANTS}
    out = {}
    for v, p in procs.items():
        stdout, stderr = p.communicate(timeout=1200)
        out[v] = {'rc': p.returncode, 'stdout': stdout, 'stderr': stderr,
                  'deck': base/v/'deck', 'record': base/v/'record'}
    return out


@pytest.fixture(scope='module')
def regenerated(tmp_path_factory):
    """Both variants regenerated concurrently into a fresh tmp directory,
    with every deck file under reactors/ hashed before and after."""
    if not HAVE_OPENMC:
        pytest.skip('the generator needs the openmc Python package')
    before = _snapshot()
    runs = _run_both(tmp_path_factory.mktemp('msre_regen'))
    runs['snapshots'] = (before, _snapshot())
    return runs


@pytest.mark.parametrize('variant', VARIANTS)
def test_dk2_committed_decks_are_the_decks_of_record(variant):
    """DK2 stand-in without the generator: the committed files carry the
    sha256 of the generated decks of record."""
    for name in DECK_FILES:
        assert _sha256(DECKS[variant]/name) == DECK_SHA256[variant][name], name


@needs_openmc
@pytest.mark.parametrize('variant', VARIANTS)
def test_dk2_regeneration_reproduces_the_committed_deck(regenerated, variant):
    """DK2: regeneration into tmp gives the committed deck byte for byte and
    the corrections record of record; its manifest says c0 passed DK1
    before and after."""
    run = regenerated[variant]
    assert run['rc'] == 0, run['stderr']
    for name in DECK_FILES:
        assert (run['deck']/name).read_bytes() == (DECKS[variant]/name).read_bytes(), name
    assert sorted(p.name for p in run['deck'].iterdir()) == sorted(DECK_FILES)
    assert _sha256(run['record']/'corrections.json') == RECORD_SHA256[variant]
    manifest = json.loads((run['record']/'manifest.json').read_text())
    assert manifest['dk1_before']['pass'] and manifest['dk1_after']['pass']
    assert manifest['c1_sha256'] == DECK_SHA256[variant]


@needs_openmc
def test_dk2_regeneration_leaves_reactors_untouched(regenerated):
    """DK2/DK1: the generator wrote nothing under reactors/ (c0, c1, and c2
    hashed before and after both runs, no new entry)."""
    before, after = regenerated['snapshots']
    assert after == before
    assert before[str((C0/'geometry.xml').relative_to(ROOT))] == C0_SHA256['geometry.xml']


@full
@needs_openmc
def test_dk2_second_run_is_byte_identical(regenerated, tmp_path):
    """DK2 (opt-in): a second run of each variant equals the first, deck and
    record, byte for byte."""
    second = _run_both(tmp_path/'second')
    for v in VARIANTS:
        assert second[v]['rc'] == 0, second[v]['stderr']
        for name in DECK_FILES:
            assert ((second[v]['deck']/name).read_bytes()
                    == (regenerated[v]['deck']/name).read_bytes()), (v, name)
        assert ((second[v]['record']/'corrections.json').read_bytes()
                == (regenerated[v]['record']/'corrections.json').read_bytes()), v


@full
@needs_openmc
def test_dk2_generate_refuses_a_nonempty_default_deck_dir(tmp_path):
    """DK2 (opt-in): without --out the generator targets
    reactors/MSRE-OpenMC_<variant> of its own tree; in a scratch copy of the
    tree whose c1 directory is not empty it exits 2 and writes nothing."""
    tree = tmp_path/'tree'
    (tree/'scripts').mkdir(parents=True)
    shutil.copy2(SCRIPT, tree/'scripts'/SCRIPT.name)
    shutil.copytree(C0, tree/'reactors'/C0.name)
    occupied = tree/'reactors'/'MSRE-OpenMC_c1'
    occupied.mkdir()
    (occupied/'sentinel.txt').write_text('keep\n')
    record = tmp_path/'record'
    p = _generate('c1', None, record, tmp_path, script=tree/'scripts'/SCRIPT.name)
    _, stderr = p.communicate(timeout=1200)
    assert p.returncode == 2, stderr
    assert 'exists and is not empty' in stderr, stderr
    assert sorted(x.name for x in occupied.iterdir()) == ['sentinel.txt']
    assert (occupied/'sentinel.txt').read_text() == 'keep\n'
    assert not (record/'corrections.json').exists()


# =========================================================================
# DK3
# =========================================================================

def _expected_diff(variant: str) -> dict:
    """The c0 -> deck element changes CR1-CR6 prescribe, derived from the
    card and c0's XML (fields as in _diff)."""
    e0 = _elements(C0)
    basket = _basket_id(variant)
    exp = {('material', m): ('changed', frozenset({'temperature'}))
           for m in IN_VESSEL if m != SALT}
    exp[('material', SALT)] = ('changed', frozenset(
        {'temperature', 'density', 'nuclides'} if variant == 'c1' else {'temperature'}))
    exp[('material', SHIELD)] = ('changed', frozenset({'density', 'nuclides'}))
    exp[('material', basket)] = ('added', frozenset())
    # CR3: the overlapping gas cells of the three rod thimbles go; the layer
    # cells, the thimble gas and the inner INOR-8 cell are rewritten.
    removed_cells = {OVERLAP_CELL[u] for u in ROD_CHANGED}
    for u, cells in ROD_CHANGED.items():
        exp.update({('cell', c): ('changed', frozenset({'region'})) for c in cells})
    # CR4: the three parent cylinders take the pipe's outer radius.
    for name in RODS:
        exp[('surface', POSITIONS[name][3])] = ('changed', frozenset({'coeffs'}))
    # CR5: the basket position's above-core universe and its parent cell
    # go, the 56635 exclusions go, the in-core cells inside 2.54 cm are
    # re-filled with the basket mixture.
    _, b_universe, b_parent, b_cylinder, _ = POSITIONS['basket']
    removed_cells |= {k[1] for k, v in e0.items()
                      if k[0] == 'cell' and v.get('universe') == str(b_universe)}
    removed_cells.add(b_parent)
    exp.update({('cell', c): ('changed', frozenset({'region'})) for c in EXCLUSION_CELLS})
    exp.update({('cell', c): ('changed', frozenset({'material'}))
                for c in _basket_incore_cells()})
    exp.update({('cell', c): ('removed', frozenset()) for c in removed_cells})
    # surfaces referenced in c0 only by removed cells or the removed
    # exclusions go, except c0's rod-1 tip plane, which c1 keeps as rod 1's
    # tip (CR3: z_tip = 203.9365 cm is c0's own rod-1 value).
    refs = defaultdict(set)
    for (kind, cid), el in e0.items():
        if kind == 'cell':
            for s in _region_surfaces(el.get('region')):
                refs[s].add(cid)
    for s, cells in refs.items():
        allowed = removed_cells | (set(EXCLUSION_CELLS) if s == b_cylinder else set())
        if cells <= allowed and not _is_rod1_tip(s):
            exp[('surface', s)] = ('removed', frozenset())
    for key in _added_surfaces(variant):
        exp[key] = ('added', frozenset())
    return exp


def _is_rod1_tip(sid: int) -> bool:
    el = _elements(C0)[('surface', sid)]
    return (el['type'] == 'z-plane' and float(el['coeffs']) == ROD_TIP
            and _elements(C0)[('cell', OVERLAP_CELL[1336])]['region'].endswith(f'-{sid}'))


def _added_surfaces(variant: str) -> set:
    e0, e1 = _elements(C0), _elements(DECKS[variant])
    return {k for k in e1.keys() - e0.keys() if k[0] == 'surface'}


@lru_cache(maxsize=None)
def _basket_incore_cells() -> frozenset:
    """The c0 cells that hold the points r < 2.54 cm of the basket position
    in the core (the position's lattice universe and its fills), found by
    the locator on a polar grid, not by id."""
    center = POSITIONS['basket'][0]
    pts = [(center[0] + r * math.cos(a), center[1] + r * math.sin(a), z)
           for r in (0.3, 1.0, 1.7, 2.3, 2.45, 2.53) for a in np.linspace(0.1, 6.2, 9)
           for z in (0.5, 3.0, 6.0, 6.7, 40.0, 120.0, 169.9)]
    return frozenset(int(c) for c in _csg('c0').locate(pts)['cell'])


@pytest.mark.parametrize('variant', VARIANTS)
def test_dk3_copied_files_are_c0_bytes(variant):
    """DK3/CR7: settings, tallies, and plots are c0's bytes."""
    for name in COPIED:
        assert (DECKS[variant]/name).read_bytes() == (C0/name).read_bytes(), name


def test_dk3_c2_geometry_is_c1_geometry():
    """The owner's c2 keeps c1's geometry byte for byte."""
    assert (DECKS['c2']/'geometry.xml').read_bytes() == (DECKS['c1']/'geometry.xml').read_bytes()


def test_dk3_structure_of_c0_matches_the_card():
    """The ids the expectation uses are c0's: thimble positions and their
    universes (D7, Q18), the rod universes' cells and materials in file
    order, the four in-core lattice universes, and the basket cells."""
    e0, g0 = _elements(C0), _csg('c0')
    for name, (center, universe, parent, cylinder, lattice_u) in POSITIONS.items():
        cell = e0[('cell', parent)]
        assert cell['fill'] == str(universe) and cell['universe'] == str(g0.root)
        assert [float(v) for v in cell['translation'].split()] == [*center, 0.0]
        assert cell['region'] == f'2 -56614 -{cylinder}'
        cyl = [float(v) for v in e0[('surface', cylinder)]['coeffs'].split()]
        assert cyl == [*center, C0_THIMBLE_R]
        assert g0.lattice_universe(1334, *center) == lattice_u
    assert float(e0[('surface', 2)]['coeffs']) == LATTICE_TOP
    assert float(e0[('surface', 56614)]['coeffs']) == THIMBLE_TOP
    for u, cells in ROD_CELLS_C0.items():
        listed = [k[1] for k, v in e0.items() if k[0] == 'cell' and v.get('universe') == str(u)]
        assert tuple(listed) == cells
        layers = [c for c in cells if c != OVERLAP_CELL[u]]
        assert [int(e0[('cell', c)]['material']) for c in layers] == [
            GAS, INCONEL, HELIUM, POISON, HELIUM, INCONEL, GAS, INOR8, INOR8]
        assert int(e0[('cell', OVERLAP_CELL[u])]['material']) == GAS
    assert ROD_CELL_MATERIALS == {c: int(e0[('cell', c)]['material'])
                                  for c in ROD_CELLS_C0[1336] if c != 5000}
    assert _basket_incore_cells() == {2336, 2337, 2340, 2341}
    assert {k[1] for k in e0 if k[0] == 'material'} == set(IN_VESSEL) | set(EX_VESSEL)
    assert sum(k[0] == 'lattice' for k in e0) == 1
    for sid in (11, 56613, 56617):
        assert e0[('surface', sid)].get('boundary') == 'vacuum'


@pytest.mark.parametrize('variant', VARIANTS)
def test_dk3_diff_is_exactly_the_corrections(variant):
    """DK3: the element diff c0 -> deck equals the card-derived set, 69
    elements, nothing else (the lattice and every other cell, surface and
    material unchanged)."""
    got = _diff(_elements(C0), _elements(DECKS[variant]))
    exp = _expected_diff(variant)
    extra = {k: got[k] for k in got.keys() - exp.keys()}
    missing = {k: exp[k] for k in exp.keys() - got.keys()}
    wrong = {k: (got[k], exp[k]) for k in got.keys() & exp.keys() if got[k] != exp[k]}
    assert not extra and not missing and not wrong, (extra, missing, wrong)
    assert len(got) == 69
    actions = Counter((k[0], v[0]) for k, v in got.items())
    assert actions == Counter({('material', 'changed'): 10, ('material', 'added'): 1,
                               ('cell', 'removed'): 14, ('cell', 'changed'): 28,
                               ('surface', 'changed'): 3, ('surface', 'added'): 3,
                               ('surface', 'removed'): 10})


@pytest.mark.parametrize('variant', VARIANTS)
def test_dk3_changed_elements_carry_the_card_content(variant):
    """DK3 content: parent cylinders keep their centers and take 3.01625 cm;
    the head, vessel-head, and air cells lose exactly the 56635 terms; the
    basket cells take the added material; added surfaces are rod-tip planes
    at z_tip and the pipe's inner cylinder (2.62509 cm about the universe
    origin), each referenced; every referenced surface exists, and no
    surface is left unreferenced that c0 referenced."""
    e0, e1 = _elements(C0), _elements(DECKS[variant])
    basket = _basket_id(variant)
    for name in RODS:
        sid = POSITIONS[name][3]
        old = [float(v) for v in e0[('surface', sid)]['coeffs'].split()]
        new = e1[('surface', sid)]['coeffs'].split()
        assert [float(v) for v in new[:2]] == old[:2] and new[2] == '3.01625'
        assert float(new[2]) == pytest.approx(PIPE_OUT, rel=0, abs=1e-12)
        assert e1[('surface', sid)]['type'] == 'z-cylinder'
    for cid in EXCLUSION_CELLS:
        region = e0[('cell', cid)]['region']
        for term in EXCLUSION_TERMS:
            region = region.replace(term, '')
        assert '56635' not in region
        assert e1[('cell', cid)]['region'] == region, cid
    for cid in _basket_incore_cells():
        assert e1[('cell', cid)]['material'] == str(basket)
    referenced = set()
    for (kind, _), el in e1.items():
        if kind == 'cell':
            referenced |= _region_surfaces(el.get('region'))
    for key in _added_surfaces(variant):
        el = e1[key]
        coeffs = [float(v) for v in el['coeffs'].split()]
        assert (el['type'], coeffs) in (('z-plane', [ROD_TIP]),
                                        ('z-cylinder', [0.0, 0.0, PIPE_IN])), (key, el)
        assert el.get('boundary') is None and key[1] in referenced
    surfaces1 = {k[1] for k in e1 if k[0] == 'surface'}
    assert referenced <= surfaces1
    referenced0 = set()
    for (kind, _), el in e0.items():
        if kind == 'cell':
            referenced0 |= _region_surfaces(el.get('region'))
    assert (surfaces1 - referenced) <= (set(k[1] for k in e0 if k[0] == 'surface')
                                        - referenced0)
    fills = {el.get('fill') for (kind, _), el in e1.items() if kind == 'cell'}
    assert str(POSITIONS['basket'][1]) not in fills
    for name in RODS:
        assert str(POSITIONS[name][1]) in fills


def test_dk3_c1_and_c2_differ_only_in_the_salt():
    """c1 and c2 differ in material 11 and in the basket mixture only."""
    got = _diff(_elements(DECKS['c1']), _elements(DECKS['c2']))
    assert set(got) == {('material', SALT), ('material', _basket_id('c1'))}
    assert _basket_id('c1') == _basket_id('c2')
    assert got[('material', SALT)] == ('changed', frozenset({'density', 'nuclides'}))
    assert got[('material', _basket_id('c1'))] == ('changed', frozenset({'nuclides'}))


def _expected_sources(variant: str) -> dict:
    """The correction each element change belongs to, from the card: CR1
    the salt (c1), CR2 the temperatures, CR3 the rods, CR4 the pipe (the
    thimble gas cell takes both: it fills the rod's span and reaches the
    pipe), CR5 the baskets, and CR6 the shield; a removed surface takes the
    corrections of the removed cells that referenced it."""
    e0 = _elements(C0)
    out = {('material', m): {'temperature': {'CR2'}} for m in IN_VESSEL}
    if variant == 'c1':
        out[('material', SALT)].update(density={'CR1'}, nuclides={'CR1'})
    out[('material', SHIELD)] = {'density': {'CR6'}, 'nuclides': {'CR6'}}
    out[('material', _basket_id(variant))] = {'CR5', 'CR2'}
    cell_cr = {}
    for u, cells in ROD_CHANGED.items():
        out.update({('cell', c): {'region': {'CR3'}} for c in cells[:5]})
        out[('cell', cells[5])] = {'region': {'CR3', 'CR4'}}
        out[('cell', cells[6])] = {'region': {'CR4'}}
        cell_cr[OVERLAP_CELL[u]] = {'CR3'}
    _, b_universe, b_parent, b_cylinder, _ = POSITIONS['basket']
    for (kind, cid), el in e0.items():
        if kind == 'cell' and (el.get('universe') == str(b_universe) or cid == b_parent):
            cell_cr[cid] = {'CR5'}
    out.update({('cell', c): cr for c, cr in cell_cr.items()})
    out.update({('cell', c): {'region': {'CR5'}} for c in EXCLUSION_CELLS})
    out.update({('cell', c): {'material': {'CR5'}} for c in _basket_incore_cells()})
    for name in RODS:
        out[('surface', POSITIONS[name][3])] = {'coeffs': {'CR4'}}
    for key, (action, _) in _expected_diff(variant).items():
        if key[0] != 'surface' or action == 'changed':
            continue
        if action == 'added':
            out[key] = {'CR3'} if _elements(DECKS[variant])[key]['type'] == 'z-plane' else {'CR4'}
        else:
            users = {cid for (kind, cid), el in e0.items()
                     if kind == 'cell' and key[1] in _region_surfaces(el.get('region'))}
            out[key] = set().union(*(cell_cr.get(c, {'CR5'}) for c in users))
    return out


def _sources(text: str) -> set:
    assert re.fullmatch(r'CR[1-6](, CR[1-6])*', text), text
    return set(text.split(', '))


def _check_record(record: dict, variant: str) -> None:
    e0, e1 = _elements(C0), _elements(DECKS[variant])
    got = _diff(e0, e1)
    sources = _expected_sources(variant)
    entries = {(e['kind'], int(e['id'])): e for e in record['entries']}
    assert len(entries) == len(record['entries']), 'duplicate record entries'
    assert set(entries) == set(got), (set(entries) ^ set(got))
    for key, entry in entries.items():
        action, fields = got[key]
        assert entry['action'] == action, key
        if action == 'changed':
            assert set(entry['changes']) == set(fields), key
            for f, change in entry['changes'].items():
                assert change['old'] == e0[key].get(f), (key, f)
                assert change['new'] == e1[key].get(f), (key, f)
                assert _sources(change['source']) == sources[key][f], (key, f)
        else:
            el = (e1 if action == 'added' else e0)[key]
            want = {k: v for k, v in el.items() if k != 'other'}
            if key[0] == 'material' and not want.get('sab'):
                want.pop('sab', None)
            have = dict(entry['element'])
            if key[0] == 'material' and not have.get('sab'):
                have.pop('sab', None)
            assert have == want, key
            assert _sources(entry['source']) == sources[key], key
    assert record['counts'][variant] == {
        'cells': sum(k[0] == 'cell' for k in e1), 'surfaces': sum(k[0] == 'surface' for k in e1),
        'materials': sum(k[0] == 'material' for k in e1)}
    assert record['c0']['sha256'] == C0_SHA256
    assert record[variant]['sha256'] == DECK_SHA256[variant]


@needs_openmc
@pytest.mark.parametrize('variant', VARIANTS)
def test_dk3_diff_matches_the_regenerated_record(regenerated, variant):
    """DK3 against the record: the regenerated corrections record lists
    exactly the changed elements, each old and new value as in the XML and
    each with the correction it belongs to."""
    record = json.loads((regenerated[variant]['record']/'corrections.json').read_text())
    assert record.get('variant', 'c1') == variant
    _check_record(record, variant)


@pytest.mark.parametrize('variant', VARIANTS)
def test_dk3_diff_matches_the_record_of_record(variant):
    """DK3 against the record of record (00runs/tfm_msre/2026-10-13), when
    present: same sha256 as pinned and the same content check."""
    root = _records_root()
    path = None if root is None else root/RECORD_DIRS[variant]/'corrections.json'
    if path is None or not readable_file(path):
        pytest.skip(f'record of record absent or unreadable '
                    f'({RECORD_DATE_DIR}/{RECORD_DIRS[variant]})')
    assert _sha256(path) == RECORD_SHA256[variant]
    _check_record(json.loads(path.read_text()), variant)


# =========================================================================
# DK4
# =========================================================================

def test_dk4_c1_salt_is_cr1():
    """DK4 c1: the salt of CR1 from the test author's own arithmetic."""
    salt0 = _materials(C0)[SALT]
    salt1 = _materials(DECKS['c1'])[SALT]
    reading = _salt_reading(salt1)
    scale = (100.0 - UF4_CRIT) / (100.0 - UF4_TABLE21)
    want = {name: m * scale for name, m in CARRIER}
    want['UF4'] = UF4_CRIT
    for name, value in want.items():
        assert abs(reading['mol'][name] / value - 1) <= 1e-9, (name, reading['mol'][name])
    assert abs(reading['f_ratio'] - 1) <= 1e-12
    assert abs(reading['u235_u'] - U235_CRIT / UF4_CRIT) <= 1e-12
    reading0 = _salt_reading(salt0)
    assert abs(reading['li7_li'] - reading0['li7_li']) <= 1e-12
    assert round(100 * reading['li7_li'], 5) == 99.99417                # CR1 text
    for n in ZR:
        assert abs(reading['zr'][n] - reading0['zr'][n]) <= 1e-12, n
    assert abs(reading['sum'] - 1) <= 1e-13
    ao = _ao(salt1)
    construction = _cr1_atom_fractions(salt0)
    assert set(ao) == set(construction)                     # no U-234 or U-236
    for n, v in construction.items():
        assert abs(ao[n] / v - 1) <= 1e-12, (n, ao[n], v)
    assert salt1['density'] == {'units': 'g/cm3', 'value': SALT_DENSITY_C1}
    lb_ft3 = 134 * 453.59237 / (12 * 2.54)**3                # g/cm3
    assert abs(float(SALT_DENSITY_C1) - lb_ft3) < 5e-6
    # the card's rounded CR1 numbers
    for name, value in {'LiF': 65.04526, 'BeF2': 29.12026, 'ZrF4': 5.00348,
                        'UF4': 0.83100}.items():
        assert abs(reading['mol'][name] - value) <= 5e-6, name
    rounded = {'Li7': (0.26373, 5e-6), 'Li6': (1.538e-5, 5e-9), 'Be9': (0.11808, 5e-6),
               'F19': (0.59452, 5e-6), 'U235': (1.17994e-3, 5e-9), 'U238': (2.18957e-3, 5e-9)}
    for n, (value, half) in rounded.items():
        assert abs(ao[n] - value) <= half, n
    assert abs(sum(ao[n] for n in ZR) - 0.020288) <= 5e-7
    density = sum(_atom_densities(salt1).values())
    assert abs(density - 0.076674) <= 5e-7, density


def test_dk4_c2_salt_is_c0_salt_at_922_k():
    """DK4 c2: material 11 is c0's element except its temperature (the
    owner's 'c0 salt exactly, 922 K'), with card D4's reading: fluorine
    0.61% below stoichiometric, U-234/U-236 kept, 2.3275 g/cm3."""
    salt0 = _materials(C0)[SALT]
    salt2 = _materials(DECKS['c2'])[SALT]
    assert salt2['temperature'] == T_IN_VESSEL
    assert {k: v for k, v in salt2.items() if k != 'temperature'} == {
        k: v for k, v in salt0.items() if k != 'temperature'}
    assert salt0['temperature'] == '900'
    reading = _salt_reading(salt2)
    for name, value in {'LiF': 74.654, 'BeF2': 22.453, 'ZrF4': 2.329, 'UF4': 0.564}.items():
        assert abs(reading['mol'][name] - value) <= 5e-4, name
    assert abs(reading['f_ratio'] - 0.99388) <= 5e-6
    assert abs(100 * reading['u235_u'] - 31.63) <= 5e-3
    assert abs(100 * reading['li7_li'] - 99.994) <= 5e-4
    assert {'U234', 'U236'} <= set(_ao(salt2))
    assert salt2['density'] == {'units': 'g/cm3', 'value': '2.3275'}
    assert abs(sum(_atom_densities(salt2).values()) - 0.09098) <= 5e-6


@pytest.mark.parametrize('variant', VARIANTS)
def test_dk4_temperatures(variant):
    """DK4/CR2: every in-vessel material and the basket mixture at
    922.039 K (1200 F), the ex-vessel materials at 300 K, and no other
    material in the deck."""
    mats = _materials(DECKS[variant])
    basket = _basket_id(variant)
    assert set(mats) == set(IN_VESSEL) | set(EX_VESSEL) | {basket}
    for m in (*IN_VESSEL, basket):
        assert mats[m]['temperature'] == T_IN_VESSEL, m
    for m in EX_VESSEL:
        assert mats[m]['temperature'] == T_EX_VESSEL, m
    assert abs(float(T_IN_VESSEL) - ((1200 - 32) * 5 / 9 + 273.15)) < 5e-4


@pytest.mark.parametrize('variant', VARIANTS)
def test_dk4_basket_is_the_cr5_mixture(variant):
    """DK4/CR5: the basket material is the volume mixture of the deck's own
    INOR-8, graphite, and salt; the fractions recovered by least squares
    equal TM-728's basket geometry within 1e-9 (and the card's rounded
    values), the residual is roundoff, and the graphite S(a,b) is kept."""
    mats = _materials(DECKS[variant])
    basket = mats[_basket_id(variant)]
    assert basket['density'] == {'units': 'sum'}
    parts = [_atom_densities(mats[m]) for m in (INOR8, GRAPHITE, SALT)]
    target = _atom_densities(basket)
    assert set(target) == set().union(*parts)
    f, residual = _mixture_fit(target, parts)
    for got, key in zip(f, ('inor8', 'graphite', 'salt')):
        assert abs(got - BASKET_FRACTIONS[key]) <= 1e-9, (key, got)
        assert abs(got - BASKET_CARD[key]) <= 5e-6, key
    assert residual <= 1e-12, residual
    assert basket['sab'] == mats[GRAPHITE]['sab'] == [{'name': 'c_Graphite'}]
    assert basket['other'] == []


@pytest.mark.parametrize('variant', VARIANTS)
def test_dk4_shield_is_the_cr6_mixture(variant):
    """DK4/CR6: the shield fill is 50/50 by volume c0's steel (material 30)
    and c0's water (the old material 31), at 300 K, with the water S(a,b)."""
    mats0, mats = _materials(C0), _materials(DECKS[variant])
    shield = mats[SHIELD]
    assert shield['density'] == {'units': 'sum'}
    assert mats[STEEL] == mats0[STEEL]
    parts = [_atom_densities(mats0[STEEL]), _atom_densities(mats0[SHIELD])]
    target = _atom_densities(shield)
    assert set(target) == set().union(*parts)
    f, residual = _mixture_fit(target, parts)
    assert np.abs(f - 0.5).max() <= 1e-9, f
    assert residual <= 1e-12, residual
    assert shield['sab'] == mats0[SHIELD]['sab'] == [{'name': 'c_H_in_H2O'}]
    assert shield['name'] == mats0[SHIELD]['name'] and shield['temperature'] == T_EX_VESSEL


@needs_openmc
def test_atomic_masses_are_openmc_s():
    """The embedded mass table is openmc.data.atomic_mass, value for value
    (the convention the record names), and Avogadro is openmc's."""
    import openmc.data
    for name, mass in ATOMIC_MASS.items():
        assert openmc.data.atomic_mass(name) == mass, name
    assert openmc.data.AVOGADRO == AVOGADRO


# =========================================================================
# DK5
# =========================================================================

def test_dk5_region_parser():
    """The region grammar on synthetic surfaces: complement over
    intersection over union, parentheses, signed halfspaces."""
    signs = [(a, b, c) for a in (-1.0, 1.0) for b in (-1.0, 1.0) for c in (-1.0, 1.0)]
    X = np.array(signs)
    g = CSG.__new__(CSG)
    g.surfaces = {1: ('x-plane', np.array([0.0])), 2: ('y-plane', np.array([0.0])),
                  3: ('z-plane', np.array([0.0]))}
    cases = {'1 | 2 3': lambda a, b, c: a > 0 or (b > 0 and c > 0),
             '(1 | 2) 3': lambda a, b, c: (a > 0 or b > 0) and c > 0,
             '~(1 | -2) 3': lambda a, b, c: not (a > 0 or b < 0) and c > 0,
             '-1 ~2 | -3': lambda a, b, c: (a < 0 and not b > 0) or c < 0,
             '~~1 -2': lambda a, b, c: a > 0 and b < 0}
    for text, truth in cases.items():
        got = g._eval(parse_region(text), X, {})
        assert list(got) == [truth(*s) for s in signs], text
    for bad in ('1 (2', '1 2)', '| 1', '1 x 2', '0 1'):
        with pytest.raises(ValueError):
            parse_region(bad)


@needs_openmc
@pytest.mark.parametrize('name', ('c0', 'c1', 'c2'))
def test_dk5_locator_agrees_with_openmc(name):
    """The locator's first-cell material equals openmc.Geometry.find's on the
    probes and 1500 sampled points (openmc Python API, no libopenmc)."""
    import warnings
    import openmc
    deck = C0 if name == 'c0' else DECKS[name]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        geometry = openmc.Geometry.from_xml(deck/'geometry.xml',
                                            openmc.Materials.from_xml(deck/'materials.xml'))
    P = np.vstack([dk5_sample(1500, seed=7), dk5_probes()])
    mine = _csg(name).locate(P)
    bad = []
    for k, p in enumerate(P):
        cell = geometry.find(tuple(p))[-1]
        theirs = cell.fill.id if isinstance(cell.fill, openmc.Material) else None
        if theirs != mine['material'][k] or cell.id != mine['cell'][k]:
            bad.append((tuple(p), theirs, int(mine['material'][k])))
    assert not bad, bad[:5]


def test_dk5_c0_power_finds_the_four_overlap_pairs():
    """DK5 power: on c0 the locator finds exactly the four gas/poison pairs
    of D7 (also from the random sample alone) and no hole."""
    res = _dk5_located('c0', DK5_N)
    assert set(res['overlaps']) == D7_PAIRS, res['overlaps']
    assert not res['holes'] and (res['material'] >= 0).all()
    n = len(dk5_sample(DK5_N))
    sample_only = _csg('c0').locate(_dk5_points(DK5_N)[:n])
    assert set(sample_only['overlaps']) == D7_PAIRS


@pytest.mark.parametrize('variant', VARIANTS)
def test_dk5a_no_overlap_no_hole(variant):
    """DK5 (a): no point in two cells of one universe, none in no cell."""
    res = _dk5_located(variant, DK5_N)
    assert not res['overlaps'], res['overlaps'].most_common(5)
    assert not res['holes'], dict(res['holes'])
    assert (res['material'] >= 0).all()


def _dk5_judged(variant):
    P = _dk5_points(DK5_N)
    c0_mat = _dk5_located('c0', DK5_N)['material']
    c0_open = _dk5_located('c0-open', DK5_N)['material']
    got = _dk5_located(variant, DK5_N)['material']
    expected, corrected, edge, category = dk5_prescription(P, c0_mat, c0_open,
                                                           _basket_id(variant))
    return P, got, expected, corrected, edge, category, c0_mat


@pytest.mark.parametrize('variant', VARIANTS)
def test_dk5b_unchanged_outside_the_corrected_regions(variant):
    """DK5 (b): outside the four cylinders above z = 0 and the shield fill,
    the material is c0's at every point."""
    P, got, _, corrected, _, _, c0_mat = _dk5_judged(variant)
    bad = np.nonzero(~corrected & (got != c0_mat))[0]
    assert bad.size == 0, [(tuple(P[k]), int(c0_mat[k]), int(got[k])) for k in bad[:5]]


@pytest.mark.parametrize('variant', VARIANTS)
def test_dk5c_corrected_regions_hold_the_prescribed_material(variant):
    """DK5 (c): inside the corrected regions the material is CR3-CR6's."""
    P, got, expected, corrected, edge, category, _ = _dk5_judged(variant)
    judged = corrected & ~edge
    bad = np.nonzero(judged & (got != expected))[0]
    assert bad.size == 0, [(category[k], tuple(P[k]), int(expected[k]), int(got[k]))
                           for k in bad[:5]]
    assert edge.sum() <= 2, int(edge.sum())


def test_dk5_sample_reaches_every_corrected_feature():
    """The judged points cover each prescribed feature (each rod layer, the
    gas below the tip, the pipe, the basket, the head above it, and the
    shield)
    with at least 9 points, so (b) and (c) have power."""
    P, _, _, corrected, edge, category, _ = _dk5_judged('c1')
    counts = Counter(category[corrected & ~edge])
    for name in RODS:
        for mat in (INCONEL, HELIUM, POISON):
            assert counts[f'{name} rod layer {mat}'] >= 9, (name, mat)
        for what in ('bore gas', 'gas below the tip', 'thimble gas', 'sched-40 pipe',
                     'in core (unchanged)', 'outside the pipe (unchanged)'):
            assert counts[f'{name} {what}'] >= 9, (name, what)
    for what in ('basket in core', 'basket position, outside 2.54 cm',
                 'above the basket position (head without thimble)', 'shield fill'):
        assert counts[what] >= 9, what
    head = (category == 'above the basket position (head without thimble)') & ~edge
    assert {int(m) for m in _dk5_located('c0-open', DK5_N)['material'][head]} >= {
        SALT, VESSEL, 28}


# =========================================================================
# P11a: the salt variants of c2 (card addendum 2026-11-20, B2-B3, SV1-SV6)
# =========================================================================
#
# ``generate --variant c2-sc|c2-sp|c2-sa|c2-sb`` writes four decks that
# differ from c2 in material 11 (the fuel salt) and material 32 (the CR5
# basket mixture rebuilt from the variant's salt) only. Every reference
# below is this module's own: the CoreForge recipe (salt.py at 22125fc and
# its parent, card SF1-SF4) is rebuilt here in plain floating point from
# the card's formulas, never through openmc's mix_materials and never from
# the generator's record; the CoreForge unit-test number densities are the
# 13 values of test/unit/msre/test_materials.py:29-33 at 22125fc (file
# sha256 0094f540..., read by the test author from the planner's evidence
# clone of TASK-20261120-02). The decks are regenerated into tmp (a path
# with a '00runs' component, which the generator requires); they need the
# openmc Python package (the generator imports it), so the module skips
# them in the CI venv.

SALT_VARIANTS = ('c2-sc', 'c2-sp', 'c2-sa', 'c2-sb')
VARIANT_CARD_ID = {'c2-sc': 'Sc', 'c2-sp': 'Sp', 'c2-sa': 'Sa', 'c2-sb': 'Sb'}
BASKET = 32
SALT13 = ('Li6', 'Li7', 'F19', 'Be9', 'Zr90', 'Zr91', 'Zr92', 'Zr94', 'Zr96',
          'U234', 'U235', 'U236', 'U238')
U_NUC = ('U234', 'U235', 'U236', 'U238')
# CoreForge salt.py:75-78, 116-121 at 22125fc (card SF4); ORNL nominal (SF6)
CF_COMPOSITION = {'LiF': 0.6488, 'BeF2': 0.2927, 'ZrF4': 0.0506, 'UF4': 0.0079}
ORNL_NOMINAL = {'LiF': 0.650, 'BeF2': 0.292, 'ZrF4': 0.050, 'UF4': 0.008}
CF_DENSITY = 2.3275
CF_U235_WT, CF_LI7_WT = 0.31355, 0.99995
CF_W234, CF_W236 = 0.0089, 0.0046            # per unit w235 (VERAIn)
ATOMS_PER_FORMULA = {'LiF': 2, 'BeF2': 3, 'ZrF4': 5, 'UF4': 5}
# natural Zr (IUPAC; openmc.data.NATURAL_ABUNDANCE, checked below)
ZR_ABUNDANCE = {'Zr90': 0.5145, 'Zr91': 0.1122, 'Zr92': 0.1715, 'Zr94': 0.1738,
                'Zr96': 0.0280}
# coreforge test/unit/msre/test_materials.py:29-33 at 22125fc (card SV3)
CF_TEST_N = {
    'Li6': 1.275735187868613e-06, 'Li7': 0.021873764212173234, 'F19': 0.049502055565221276,
    'Be9': 0.009868717929396724, 'Zr90': 0.000877756207579554, 'Zr91': 0.00019141738870831094,
    'Zr92': 0.000292585402526518, 'Zr94': 0.0002965092883913052, 'Zr96': 4.776904531045193e-05,
    'U234': 7.529656447502962e-07, 'U235': 8.424186460334052e-05,
    'U236': 3.858682025989735e-07, 'U238': 0.00018097690879985385}
C0_U_FACTOR = 1.55                       # card SF1
C0_S_CARD = 0.999129624807195            # card SF1 (printed digits)
BASKET_SALT_FRACTION = 0.1292957219416082  # card SV6
# The variant records and decks (P11a, 470baef; deterministic on the .venv
# openmc): corrections.json sha256 (equal to the tool's VARIANT_RECORD_PINS)
# and the variant materials.xml sha256. The other four files are c2's.
VARIANT_RECORD_SHA256 = {
    'c2-sc': '1289fa33233c91eea4e42f3b3b23e40495e9be964412a1cf96c99caebdff9fbe',
    'c2-sp': 'dabd57c396c09da14218888d6bfdd6c7d754252835edddf58e7325317c662c98',
    'c2-sa': '100e576c61b1e6911aaec73fe7ba1506f4e0baa1bbe403b8b777520dd928ecb0',
    'c2-sb': '24239b26f681fa61c64a17fdbd96b3bfe2e13bd1bcf304a9fd76a9ee97a8ac86'}
VARIANT_MATERIALS_SHA256 = {
    'c2-sc': 'f1175331d2c0e343bbd5670b9bc0abbc6820aa783740b00b8b4f560fa461b5cc',
    'c2-sp': '2639ded79cde12e9b573d0eff45622cb157c592cb0d3cb17b528d3d06aba3862',
    'c2-sa': '6113a3ca96d0b05136e10607058063f4aa83614bec8048435f61916784207bfa',
    'c2-sb': 'ad4828ffaa9edd0f3d6a548bcbf621bac1187120a7a28079fad748c5f900d360'}


def _wo_to_ao(w: dict) -> dict:
    t = {k: v / ATOMIC_MASS[k] for k, v in w.items()}
    s = sum(t.values())
    return {k: v / s for k, v in t.items()}


def own_coreforge_salt(composition: dict, convention: str,
                       density: float = CF_DENSITY) -> tuple[dict, dict]:
    """(atom fractions, atom/(b cm)) of CoreForge's Salt() built here from
    the card: LiF with Li-7 99.995 wt%, BeF2, ZrF4 of natural Zr, UF4 with U
    of 31.355 wt% U-235, w234 = 0.0089 w235, w236 = 0.0046 w235; the four
    compounds weighted per atom by the mole fractions themselves ('pre',
    22125fc's parent) or by x_i n_i / sum x_j n_j ('post', 22125fc)."""
    li = _wo_to_ao({'Li6': 1.0 - CF_LI7_WT, 'Li7': CF_LI7_WT})
    w = {'U234': CF_W234 * CF_U235_WT, 'U235': CF_U235_WT, 'U236': CF_W236 * CF_U235_WT}
    w['U238'] = 1.0 - w['U234'] - w['U235'] - w['U236']
    u = _wo_to_ao(w)
    per_atom = {'LiF': {'Li6': li['Li6'] / 2, 'Li7': li['Li7'] / 2, 'F19': 0.5},
                'BeF2': {'Be9': 1 / 3, 'F19': 2 / 3},
                'ZrF4': {**{k: v / 5 for k, v in ZR_ABUNDANCE.items()}, 'F19': 0.8},
                'UF4': {**{k: 0.2 * v for k, v in u.items()}, 'F19': 0.8}}
    assert convention in ('pre', 'post')
    x = {c: composition[c] * (ATOMS_PER_FORMULA[c] if convention == 'post' else 1)
         for c in per_atom}
    t = sum(x.values())
    a = dict.fromkeys(SALT13, 0.0)
    for c, f in per_atom.items():
        for k, v in f.items():
            a[k] += x[c] / t * v
    s = sum(a.values())
    a = {k: v / s for k, v in a.items()}
    n_total = density * AVOGADRO / sum(a[k] * ATOMIC_MASS[k] for k in a) * 1e-24
    return a, {k: n_total * v for k, v in a.items()}


def _elements_of(N: dict) -> dict:
    return {'Li': N['Li6'] + N['Li7'], 'Be': N['Be9'], 'Zr': sum(N[z] for z in ZR),
            'U': sum(N[u] for u in U_NUC), 'F': N['F19']}


def _metal_shares(N: dict) -> dict:
    e = _elements_of(N)
    cat = e['Li'] + e['Be'] + e['Zr'] + e['U']
    return {m: e[m] / cat for m in ('Li', 'Be', 'Zr', 'U')}


def _f_over_stoich(N: dict) -> float:
    e = _elements_of(N)
    return e['F'] / (e['Li'] + 2 * e['Be'] + 4 * e['Zr'] + 4 * e['U'])


def _mass_density(N: dict) -> float:
    return sum(v * ATOMIC_MASS[k] for k, v in N.items()) / AVOGADRO * 1e24


def _max_rel(a: dict, b: dict, keys=None) -> float:
    keys = list(b) if keys is None else keys
    return max(abs(a[k] - b[k]) / abs(b[k]) for k in keys)


_MATERIAL_BLOCK = re.compile(r'  <material [^>]*?id="(\d+)".*?</material>\n', re.S)


def _without_blocks(text: str, ids) -> tuple[str, list]:
    """The materials.xml text with the blocks of the given material ids cut
    out, and the id order of every block."""
    order = [int(m.group(1)) for m in _MATERIAL_BLOCK.finditer(text)]
    rest = _MATERIAL_BLOCK.sub(lambda m: '' if int(m.group(1)) in ids else m.group(0), text)
    return rest, order


def _generate_variant(variant, out, record, extra=(), cwd=None):
    return subprocess.run(
        [sys.executable, str(SCRIPT), 'generate', '--variant', variant, *extra,
         *(('--out', str(out)) if out is not None else ()), '--record-dir', str(record)],
        cwd=str(cwd or ROOT), env=_clean_env(), capture_output=True, text=True, timeout=600)


@pytest.fixture(scope='module')
def salt_variants(tmp_path_factory):
    """The four variants regenerated concurrently under tmp/00runs/ (decks/,
    records/), with every file under reactors/ hashed before and after."""
    if not HAVE_OPENMC:
        pytest.skip('the generator needs the openmc Python package')
    base = tmp_path_factory.mktemp('p11a_variants') / '00runs'
    before = _snapshot()
    procs = {v: subprocess.Popen(
        [sys.executable, str(SCRIPT), 'generate', '--variant', v, '--out',
         str(base / 'decks' / v), '--record-dir', str(base / 'records' / v)],
        cwd=str(ROOT), env=_clean_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True) for v in SALT_VARIANTS}
    out = {'root': base}
    for v, p in procs.items():
        stdout, stderr = p.communicate(timeout=1200)
        out[v] = {'rc': p.returncode, 'stdout': stdout, 'stderr': stderr,
                  'deck': base / 'decks' / v, 'record': base / 'records' / v}
    out['snapshots'] = (before, _snapshot())
    return out


def _variant(salt_variants, v) -> dict:
    run = salt_variants[v]
    assert run['rc'] == 0, run['stderr']
    return run


def _salt_N(deck: Path) -> dict:
    return _atom_densities(_materials_of(deck)[SALT])


def _materials_of(deck: Path) -> dict:
    return {int(el.get('id')): _material_canon(el)
            for el in ET.parse(Path(deck) / 'materials.xml').getroot()}


def test_p11a_own_recipe_reproduces_the_coreforge_unit_test():
    """The reference itself (no generator): this module's post-fix recipe
    gives the 13 CoreForge unit-test number densities within 1e-14
    relative, metal shares equal to the mole fractions, fluorine
    stoichiometric; the pre-fix recipe's metal shares are x/n renormalized
    (card SF3: Li 74.80, Be 22.50, Zr 2.334, U 0.364 %)."""
    _, N = own_coreforge_salt(CF_COMPOSITION, 'post')
    assert _max_rel(N, CF_TEST_N) <= 1e-14
    shares = _metal_shares(N)
    for m, c in zip(('Li', 'Be', 'Zr', 'U'), ('LiF', 'BeF2', 'ZrF4', 'UF4')):
        assert abs(shares[m] - CF_COMPOSITION[c]) <= 1e-14, m
    assert abs(_f_over_stoich(N) - 1.0) <= 1e-14
    _, Np = own_coreforge_salt(CF_COMPOSITION, 'pre')
    w = {m: CF_COMPOSITION[c] / ATOMS_PER_FORMULA[c]
         for m, c in zip(('Li', 'Be', 'Zr', 'U'), ('LiF', 'BeF2', 'ZrF4', 'UF4'))}
    tw = sum(w.values())
    sp = _metal_shares(Np)
    for m in w:
        assert abs(sp[m] - w[m] / tw) <= 1e-14, m
    for m, pct, half in (('Li', 74.80, 5e-3), ('Be', 22.50, 5e-3), ('Zr', 2.334, 5e-4),
                         ('U', 0.364, 5e-4)):
        assert abs(100 * sp[m] - pct) <= half, (m, 100 * sp[m])
    assert abs(_f_over_stoich(Np) - 1.0) <= 1e-14
    assert abs(sum(Np.values()) - sum(N.values())) > 1e-3     # the conventions differ


@needs_openmc
def test_p11a_zr_abundance_is_openmc_s():
    import openmc.data
    for k, v in ZR_ABUNDANCE.items():
        assert openmc.data.NATURAL_ABUNDANCE[k] == v, k


def test_p11a_own_prefix_route_reproduces_c0():
    """SF1/SV2 on the reference: the pre-fix default with every U fraction x
    1.55 and the rest x s = (1 - 1.55 u)/(1 - u) equals c0's material 11 ao
    within 1e-15 relative (13 nuclides, c0's order); s is the card's
    0.999129624807195; c0's U over the pre-fix U is 1.55 within 1e-14;
    c0's F is short of stoichiometric by the unfluorinated extra U (SF2:
    F/F_stoich 0.993885)."""
    c0 = _ao(_materials(C0)[SALT])
    assert tuple(c0) == SALT13
    a, _ = own_coreforge_salt(CF_COMPOSITION, 'pre')
    up = sum(a[u] for u in U_NUC)
    s = (1.0 - C0_U_FACTOR * up) / (1.0 - up)
    assert abs(s - C0_S_CARD) <= 1e-15
    g = {k: (C0_U_FACTOR if k in U_NUC else s) * a[k] for k in SALT13}
    assert _max_rel(g, c0) <= 1e-15
    assert abs(sum(c0[u] for u in U_NUC) / up - C0_U_FACTOR) <= 1e-14
    assert abs(_f_over_stoich(c0) - 0.993885) <= 5e-7
    # SF2: the pre-fix default is stoichiometric, so c0's F covers Li, Be, Zr
    # and only the uranium before the factor (renormalized by s): the
    # deficit is the extra uranium's 4 F per U
    e = _elements_of(c0)
    f_want = e['Li'] + 2 * e['Be'] + 4 * e['Zr'] + 4 * s * e['U'] / C0_U_FACTOR
    assert abs(e['F'] - f_want) / e['F'] <= 1e-14


@needs_openmc
@pytest.mark.parametrize('variant', SALT_VARIANTS)
def test_p11a_generate_writes_the_variant(salt_variants, variant):
    """generate --variant: exit 0; the five deck files and nothing else; the
    record (corrections.json, then manifest.json) of the pinned sha256,
    naming the variant, the card id, c2's pins as parent, and the deck it
    wrote; the materials.xml of the pinned sha256, the other four c2's."""
    run = _variant(salt_variants, variant)
    deck, rdir = run['deck'], run['record']
    assert sorted(p.name for p in deck.iterdir()) == sorted(DECK_FILES)
    assert sorted(p.name for p in rdir.iterdir()) == ['corrections.json', 'manifest.json']
    assert _sha256(rdir / 'corrections.json') == VARIANT_RECORD_SHA256[variant]
    rec = json.loads((rdir / 'corrections.json').read_text())
    assert (rec['variant'], rec['card_id']) == (variant, VARIANT_CARD_ID[variant])
    assert rec['parent']['c2']['sha256'] == DECK_SHA256['c2']
    want = {n: _sha256(deck / n) for n in DECK_FILES}
    assert rec['deck']['sha256'] == want
    assert want['materials.xml'] == VARIANT_MATERIALS_SHA256[variant]
    for n in DECK_FILES:
        if n != 'materials.xml':
            assert want[n] == DECK_SHA256['c2'][n], n
    man = json.loads((rdir / 'manifest.json').read_text())
    assert man['variant'] == variant and man['deck_sha256'] == want
    assert man['record_sha256'] == VARIANT_RECORD_SHA256[variant]
    assert man['dk1_before']['pass'] and man['dk1_after']['pass']
    # the record's material 11 is the deck's, string for string
    m11 = _materials_of(deck)[SALT]
    assert [[n, v] for n, _, v in m11['nuclides']] == rec['material_11']['nuclides']


@needs_openmc
def test_p11a_sv8_generation_leaves_reactors_untouched(salt_variants):
    """SV8/SV1: nothing under reactors/ changed and no entry appeared while
    the four variants were written; c1 and c2 still carry their pins."""
    for v in SALT_VARIANTS:
        _variant(salt_variants, v)
    before, after = salt_variants['snapshots']
    assert after == before
    for v, deck in DECKS.items():
        for n in DECK_FILES:
            assert _sha256(deck / n) == DECK_SHA256[v][n], (v, n)


@needs_openmc
@pytest.mark.parametrize('variant', SALT_VARIANTS)
def test_p11a_sv6_only_materials_11_and_32_change(salt_variants, variant):
    """SV6: geometry, settings, tallies, plots are c2's bytes; materials.xml
    with the blocks of materials 11 and 32 cut out is c2's text byte for
    byte (the same 14 ids in the same order); each other material's
    element equals c2's; every temperature is c2's (material 11 at
    922.039 K)."""
    deck = _variant(salt_variants, variant)['deck']
    c2 = DECKS['c2']
    for n in ('geometry.xml', 'settings.xml', 'tallies.xml', 'plots.xml'):
        assert (deck / n).read_bytes() == (c2 / n).read_bytes(), n
    vt, ct = (deck / 'materials.xml').read_text(), (c2 / 'materials.xml').read_text()
    vrest, vorder = _without_blocks(vt, (SALT, BASKET))
    crest, corder = _without_blocks(ct, (SALT, BASKET))
    assert vorder == corder and len(corder) == 14 and SALT in corder and BASKET in corder
    assert vrest == crest
    vm, cm = _materials_of(deck), _materials_of(c2)
    for mid in cm:
        if mid not in (SALT, BASKET):
            assert vm[mid] == cm[mid], mid
        assert vm[mid]['temperature'] == cm[mid]['temperature'], mid
    assert vm[SALT]['temperature'] == T_IN_VESSEL == vm[BASKET]['temperature']
    assert vt != ct


@needs_openmc
@pytest.mark.parametrize('variant', SALT_VARIANTS)
def test_p11a_sv6_salt_material_form(salt_variants, variant):
    """Material 11 keeps c2's attributes (id, name, depletable, 922.039 K),
    the 13 salt nuclides in c2's order as ao fractions summing to 1, a
    g/cm3 density, no S(a,b)."""
    deck = _variant(salt_variants, variant)['deck']
    m, m0 = _materials_of(deck)[SALT], _materials_of(DECKS['c2'])[SALT]
    for k in ('id', 'name', 'depletable', 'temperature'):
        assert m.get(k) == m0.get(k), k
    assert [n for n, _, _ in m['nuclides']] == list(SALT13) == [n for n, _, _ in m0['nuclides']]
    assert {k for _, k, _ in m['nuclides']} == {'ao'}
    assert m['density']['units'] == 'g/cm3' and m['sab'] == [] and m['other'] == []
    assert abs(sum(_ao(m).values()) - 1.0) <= 1e-15


@needs_openmc
@pytest.mark.parametrize('variant', SALT_VARIANTS)
def test_p11a_sv6_basket_is_cr5_of_the_variant_salt(salt_variants, variant):
    """SV6: material 32 keeps c2's attributes, density 'sum', S(a,b) and
    nuclide order; each atom density equals the CR5 mixture (this module's
    TM-728 fractions; salt 0.1292957219416082) of the variant deck's own
    INOR-8, graphite and salt within 1e-14 relative; its non-salt nuclides
    equal c2's material 32 within 1e-15, and its salt nuclides differ from
    c2's (the basket holds the variant salt)."""
    assert abs(BASKET_FRACTIONS['salt'] - BASKET_SALT_FRACTION) <= 1e-16
    deck = _variant(salt_variants, variant)['deck']
    vm, cm = _materials_of(deck), _materials_of(DECKS['c2'])
    b, b0 = vm[BASKET], cm[BASKET]
    for k in ('id', 'name', 'depletable', 'temperature', 'density', 'sab', 'other'):
        assert b.get(k) == b0.get(k), k
    assert [n for n, _, _ in b['nuclides']] == [n for n, _, _ in b0['nuclides']]
    parts = {key: _atom_densities(vm[mid]) for key, mid in
             (('inor8', INOR8), ('graphite', GRAPHITE), ('salt', SALT))}
    want = defaultdict(float)
    for key, dens in parts.items():
        for n, v in dens.items():
            want[n] += BASKET_FRACTIONS[key] * v
    got, got0 = _atom_densities(b), _atom_densities(b0)
    assert set(got) == set(want)
    assert _max_rel(got, dict(want)) <= 1e-14
    non_salt = [n for n in got0 if n not in SALT13]
    assert non_salt and _max_rel(got, got0, non_salt) <= 1e-15
    assert any(got[n] != got0[n] for n in SALT13 if n in got0)


@needs_openmc
def test_p11a_sv2_sp_is_the_prefix_default_and_reproduces_c0(salt_variants):
    """SV2, SV5 (Sp): Sp's number densities equal this module's pre-fix
    CoreForge default at 2.3275 g/cm3 within 1e-12 relative; its 13 ao
    fractions with U x 1.55 and the rest renormalized equal c0's material
    11 within 1e-15 (the card's SV2 bound); metal shares x/n renormalized
    within 1e-12; F stoichiometric within 1e-12; no extra uranium (U over
    metals 0.364 %, not c0's 0.564 %)."""
    deck = _variant(salt_variants, 'c2-sp')['deck']
    m = _materials_of(deck)[SALT]
    assert m['density']['value'] == '2.3275'
    N = _atom_densities(m)
    a_own, N_own = own_coreforge_salt(CF_COMPOSITION, 'pre')
    assert _max_rel(N, N_own) <= 1e-12
    f = _ao(m)
    assert _max_rel(f, a_own) <= 1e-12
    up = sum(f[u] for u in U_NUC)
    s = (1.0 - C0_U_FACTOR * up) / (1.0 - up)
    g = {k: (C0_U_FACTOR if k in U_NUC else s) * f[k] for k in SALT13}
    assert _max_rel(g, _ao(_materials(C0)[SALT])) <= 1e-15
    w = {mm: CF_COMPOSITION[c] / ATOMS_PER_FORMULA[c]
         for mm, c in zip(('Li', 'Be', 'Zr', 'U'), ('LiF', 'BeF2', 'ZrF4', 'UF4'))}
    tw = sum(w.values())
    sh = _metal_shares(N)
    for mm in w:
        assert abs(sh[mm] - w[mm] / tw) <= 1e-12, mm
    assert abs(_f_over_stoich(N) - 1.0) <= 1e-12
    assert abs(100 * sh['U'] - 0.3643) <= 5e-5


@needs_openmc
def test_p11a_sv3_sa_is_the_coreforge_post_fix_default(salt_variants):
    """SV3, SV5 (Sa): Sa's 13 number densities equal the CoreForge unit
    test's within 1e-12 relative and this module's post-fix recipe within
    1e-12; metal shares 0.6488/0.2927/0.0506/0.0079 within 1e-12 absolute;
    F stoichiometric within 1e-12; density 2.3275 g/cm3 as written."""
    deck = _variant(salt_variants, 'c2-sa')['deck']
    m = _materials_of(deck)[SALT]
    assert m['density']['value'] == '2.3275'
    N = _atom_densities(m)
    assert _max_rel(N, CF_TEST_N) <= 1e-12
    assert _max_rel(N, own_coreforge_salt(CF_COMPOSITION, 'post')[1]) <= 1e-12
    sh = _metal_shares(N)
    for mm, c in zip(('Li', 'Be', 'Zr', 'U'), ('LiF', 'BeF2', 'ZrF4', 'UF4')):
        assert abs(sh[mm] - CF_COMPOSITION[c]) <= 1e-12, mm
    assert abs(_f_over_stoich(N) - 1.0) <= 1e-12


@needs_openmc
def test_p11a_sv5_sb_is_the_ornl_nominal(salt_variants):
    """SV5 (Sb): the post-fix convention at 65.0/29.2/5.0/0.8 mol%: metal
    shares within 1e-12 absolute, F stoichiometric within 1e-12, number
    densities equal this module's post-fix recipe at that composition within
    1e-12, 2.3275 g/cm3, and not Sa's numbers."""
    deck = _variant(salt_variants, 'c2-sb')['deck']
    m = _materials_of(deck)[SALT]
    assert m['density']['value'] == '2.3275'
    N = _atom_densities(m)
    sh = _metal_shares(N)
    for mm, c in zip(('Li', 'Be', 'Zr', 'U'), ('LiF', 'BeF2', 'ZrF4', 'UF4')):
        assert abs(sh[mm] - ORNL_NOMINAL[c]) <= 1e-12, mm
    assert abs(_f_over_stoich(N) - 1.0) <= 1e-12
    assert _max_rel(N, own_coreforge_salt(ORNL_NOMINAL, 'post')[1]) <= 1e-12
    assert _max_rel(N, CF_TEST_N) > 1e-3


@needs_openmc
def test_p11a_sv4_sc_adds_only_fluorine(salt_variants):
    """SV4 (Sc, card Q60 default): every non-F number density equals S0's
    (c2's material 11) within 1e-12 relative; F-19 equals Li + 2 Be + 4 Zr +
    4 U within 1e-12; the mass density written is the mass of those
    densities within 1e-13 relative; the fluorine added is SF2's deficit.
    The card's SF7 row for Sc is the declined Q60 alternative (fixed mass
    density): with 2.3275 g/cm3 the U-235 ratio would be 0.995725 and U-235
    7.0170e-5, while Sc keeps S0's 7.0472e-5."""
    deck = _variant(salt_variants, 'c2-sc')['deck']
    m = _materials_of(deck)[SALT]
    N, N0 = _atom_densities(m), _salt_N(DECKS['c2'])
    assert _max_rel(N, N0, [k for k in SALT13 if k != 'F19']) <= 1e-12
    e0 = _elements_of(N0)
    f_st = e0['Li'] + 2 * e0['Be'] + 4 * e0['Zr'] + 4 * e0['U']
    assert abs(N['F19'] - f_st) / f_st <= 1e-12
    assert abs(_f_over_stoich(N) - 1.0) <= 1e-12
    rho = float(m['density']['value'])
    assert abs(rho - _mass_density(N)) / rho <= 1e-13
    assert rho > CF_DENSITY
    assert abs(CF_DENSITY / rho - 0.995725) <= 5e-7          # card SF7 (the alternative)
    assert abs(N['U235'] - 7.0472e-5) <= 5e-9 and abs(N0['U235'] - 7.0472e-5) <= 5e-9
    assert abs(N['U235'] * CF_DENSITY / rho - 7.0170e-5) <= 5e-9
    # SF2: the fluorine added is the extra uranium's, 4 e_U (1 - s/1.55) with
    # s the pre-fix renormalization (c0's F covers the U before the factor)
    a, _ = own_coreforge_salt(CF_COMPOSITION, 'pre')
    up = sum(a[u] for u in U_NUC)
    s = (1.0 - C0_U_FACTOR * up) / (1.0 - up)
    added = 4 * e0['U'] * (1 - s / C0_U_FACTOR)
    assert abs((N['F19'] - N0['F19']) - added) / added <= 1e-9


# card SF7 (atoms/(b cm), U-235 atoms/(b cm), U-235 wt% of salt), printed digits
SF7_TABLE = {'c2': (0.090983, 7.0472e-5, 1.182), 'c2-sp': (0.092138, 4.6043e-5, 0.772),
             'c2-sa': (0.083218, 8.4242e-5, 1.413), 'c2-sb': (0.083286, 8.5454e-5, 1.433)}


@needs_openmc
@pytest.mark.parametrize('variant', ('c2', 'c2-sp', 'c2-sa', 'c2-sb'))
def test_p11a_sf7_table(salt_variants, variant):
    """Card SF7 from the decks (this module's arithmetic): atom density,
    U-235 density and U-235 wt% of salt at their printed digits."""
    deck = DECKS['c2'] if variant == 'c2' else _variant(salt_variants, variant)['deck']
    N = _salt_N(deck)
    tot, u235, wt = SF7_TABLE[variant]
    assert abs(sum(N.values()) - tot) <= 5e-7
    assert abs(N['U235'] - u235) <= 5e-10
    wt_own = 100 * N['U235'] * ATOMIC_MASS['U235'] / sum(
        v * ATOMIC_MASS[k] for k, v in N.items())
    assert abs(wt_own - wt) <= 5e-4


@needs_openmc
@pytest.mark.parametrize('variant', ('c2-sp', 'c2-sa', 'c2-sb'))
def test_p11a_isotopics_are_coreforge_s(salt_variants, variant):
    """Q63 default: U isotopics CoreForge's (31.355 wt% U-235, w234 = 0.0089
    w235, w236 = 0.0046 w235) and Li-7 99.995 wt% in Sp, Sa, Sb (1e-12),
    Zr natural; Sc keeps c2's isotopics exactly."""
    N = _salt_N(_variant(salt_variants, variant)['deck'])
    mu = {k: N[k] * ATOMIC_MASS[k] for k in U_NUC}
    tu = sum(mu.values())
    assert abs(mu['U235'] / tu - CF_U235_WT) <= 1e-12
    assert abs(mu['U234'] / mu['U235'] - CF_W234) <= 1e-12
    assert abs(mu['U236'] / mu['U235'] - CF_W236) <= 1e-12
    ml = N['Li7'] * ATOMIC_MASS['Li7']
    assert abs(ml / (ml + N['Li6'] * ATOMIC_MASS['Li6']) - CF_LI7_WT) <= 1e-12
    zr = sum(N[z] for z in ZR)
    for z in ZR:
        assert abs(N[z] / zr - ZR_ABUNDANCE[z]) <= 1e-12, z
    Nc, N0 = _salt_N(_variant(salt_variants, 'c2-sc')['deck']), _salt_N(DECKS['c2'])
    for grp in (U_NUC, ('Li6', 'Li7'), ZR):
        t, t0 = sum(Nc[k] for k in grp), sum(N0[k] for k in grp)
        for k in grp:
            assert abs(Nc[k] / t - N0[k] / t0) <= 1e-13, k


def _load_generator():
    spec = importlib.util.spec_from_file_location('_msre_deck_c1_p11a_under_test', SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@needs_openmc
@pytest.mark.parametrize('variant', SALT_VARIANTS)
def test_p11a_check_passes_on_the_regenerated_variant(salt_variants, variant, tmp_path):
    """check --record <variant record> --deck <its deck>: exit 0, check.json
    then manifest.json; DK1, the byte-for-byte regeneration and every SV
    item pass; the variant's own items are present (SV2 Sp, SV3 Sa, SV4 Sc,
    SV5 Sp/Sa/Sb) with deviations within the card's bounds."""
    run = _variant(salt_variants, variant)
    cdir = tmp_path / '00runs' / 'check'
    p = subprocess.run([sys.executable, str(SCRIPT), 'check', '--record',
                        str(run['record'] / 'corrections.json'), '--deck', str(run['deck']),
                        '--check-dir', str(cdir)], cwd=str(ROOT), env=_clean_env(),
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    chk = json.loads((cdir / 'check.json').read_text())
    assert chk['pass'] is True and all(chk['verdicts'].values())
    assert all(chk['regeneration'].values())
    items = chk['SV']['items']
    assert all(i['pass'] for i in items.values()) and chk['SV']['failed'] == []
    crit = {i['criterion'] for i in items.values()}
    want = {'c2-sp': {'SV2', 'SV5', 'SV6'}, 'c2-sa': {'SV3', 'SV5', 'SV6'},
            'c2-sc': {'SV4', 'SV6'}, 'c2-sb': {'SV5', 'SV6'}}[variant]
    assert crit == want
    bounds = {'SV2': 1e-15, 'SV3': 1e-12, 'SV4': 1e-12, 'SV5': 1e-12}
    for i in items.values():
        if i['criterion'] in bounds:
            assert i['deviation'] <= bounds[i['criterion']], i
    assert json.loads((cdir / 'manifest.json').read_text())['pass'] is True


def _tamper(src: Path, dst: Path, fn) -> Path:
    shutil.copytree(src, dst)
    p = dst / 'materials.xml'
    p.write_text(fn(p.read_text()))
    return dst


def _swap_block(text: str, ref: str, mid: int) -> str:
    blocks = {int(m.group(1)): m.group(0) for m in _MATERIAL_BLOCK.finditer(ref)}
    return _MATERIAL_BLOCK.sub(lambda m: blocks[mid] if int(m.group(1)) == mid
                               else m.group(0), text)


def _edit_block(text: str, mid: int, fn) -> str:
    out = _MATERIAL_BLOCK.sub(lambda m: fn(m.group(0)) if int(m.group(1)) == mid
                              else m.group(0), text)
    assert out != text, mid
    return out


def _scale_value(text: str, mid: int, name: str, factor: float) -> str:
    return _edit_block(text, mid, lambda b: re.sub(
        rf'ao="([^"]+)" name="{name}"',
        lambda q: f'ao="{float(q.group(1)) * factor!r}" name="{name}"', b))


SV_TAMPER = {   # case -> (variant, edit of materials.xml, an item name expected to fail)
    'basket not rebuilt (c2 32 kept)': (
        'c2-sa', lambda t: _swap_block(t, (DECKS['c2'] / 'materials.xml').read_text(), BASKET),
        'SV6 material 32 salt part'),
    'INOR-8 changed': ('c2-sb', lambda t: _edit_block(t, INOR8, lambda b: b.replace(
        'value="8.7745"', 'value="8.7746"')), 'SV6 material 16 equals c2'),
    'salt at 900 K': ('c2-sb', lambda t: t.replace(
        'id="11" name="Salt" temperature="922.039"', 'id="11" name="Salt" temperature="900"'),
        'SV6 temperatures as c2'),
    'Sp U raised': ('c2-sp', lambda t: _scale_value(t, SALT, 'U235', 1 + 1e-6),
                    'SV2 pre-fix route'),
    'Sa Li-7 changed': ('c2-sa', lambda t: _scale_value(t, SALT, 'Li7', 1 + 1e-9),
                        'SV3 number densities'),
    'Sc F short': ('c2-sc', lambda t: _scale_value(t, SALT, 'F19', 1 - 1e-9),
                   'SV4 F / F_stoich'),
    'Sb U share': ('c2-sb', lambda t: _scale_value(t, SALT, 'U238', 1 + 1e-6),
                   'SV5 metal share U'),
}


@needs_openmc
@pytest.mark.parametrize('case', list(SV_TAMPER))
def test_p11a_sv_checks_catch_a_tampered_deck(salt_variants, tmp_path, case):
    """The generator's own SV2-SV6 (sv_checks) fail on a variant deck edited
    in one place, with the expected item among the failures."""
    variant, fn, item = SV_TAMPER[case]
    G = _load_generator()
    deck = _tamper(_variant(salt_variants, variant)['deck'], tmp_path / 'deck', fn)
    res = G.sv_checks(variant, deck, DECKS['c2'])
    assert res['pass'] is False
    assert any(k.startswith(item) for k in res['failed']), res['failed']


@needs_openmc
def test_p11a_check_fails_on_a_deck_of_another_variant(salt_variants, tmp_path):
    """check with Sa's record on Sb's deck: exit 1 (the regeneration and the
    record's deck sha256 differ), the record written."""
    sa, sb = _variant(salt_variants, 'c2-sa'), _variant(salt_variants, 'c2-sb')
    cdir = tmp_path / '00runs' / 'check'
    p = subprocess.run([sys.executable, str(SCRIPT), 'check', '--record',
                        str(sa['record'] / 'corrections.json'), '--deck', str(sb['deck']),
                        '--check-dir', str(cdir)], cwd=str(ROOT), env=_clean_env(),
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 1, p.stdout + p.stderr
    chk = json.loads((cdir / 'check.json').read_text())
    assert chk['regeneration']['deck_equal_record'] is False and chk['pass'] is False


GEN_REFUSALS = {   # case -> (extra args, out, record dir) relative to tmp/00runs
    'out under reactors/': ((), 'reactors/c2-sa', 'rec'),
    'record dir under reactors/': ((), 'deck', 'reactors/rec'),
    'out equals the record dir': ((), 'same', 'same'),
    'no --out': ((), None, 'rec'),
    'rod tips not the default': (('--rod-tips', '200', '203.9365', '203.9365'), 'deck', 'rec'),
    'out exists and is not empty': ((), 'full', 'rec'),
}


@needs_openmc
@pytest.mark.parametrize('case', list(GEN_REFUSALS))
def test_p11a_generate_refusals(tmp_path, case):
    """generate --variant c2-sa refuses (exit 2, no deck and no record
    written): an output or record directory with a 'reactors' component, the
    two directories equal, no --out (never the reactors/ default), rod tips
    other than c2's, a non-empty --out."""
    extra, out, rec = GEN_REFUSALS[case]
    base = tmp_path / '00runs'
    base.mkdir()
    if out == 'full':
        (base / 'full').mkdir()
        (base / 'full' / 'x.txt').write_text('x\n')
    before = _snapshot()
    p = _generate_variant('c2-sa', None if out is None else base / out, base / rec, extra)
    assert p.returncode == 2, (case, p.stdout, p.stderr)
    assert not (base / rec / 'corrections.json').exists()
    assert not (base / rec / 'manifest.json').exists()
    if out not in (None, 'full'):
        assert not (base / out / 'materials.xml').exists()
    assert _snapshot() == before
    assert not (REACTORS / 'MSRE-OpenMC_c2-sa').exists()


@needs_openmc
def test_p11a_variant_output_path_rule(tmp_path):
    """variant_output_path: a path with a '00runs' component and none named
    'reactors' only (no file is written by the rule)."""
    G = _load_generator()
    ok = tmp_path / '00runs' / 'x' / 'deck'
    assert G.variant_output_path(ok, '--out') == ok.resolve()
    for bad in (Path('/nonexistent-p11a/deck'), tmp_path / '00runs' / 'reactors' / 'deck',
                ROOT / 'reactors' / 'MSRE-OpenMC_c2-sa', ROOT / 'docs' / 'deck'):
        if '00runs' in bad.resolve().parts and 'reactors' not in bad.resolve().parts:
            continue
        with pytest.raises(Exception, match='reactors|00runs'):
            G.variant_output_path(bad, '--out')
    assert not (ROOT / 'docs' / 'deck').exists()


# =========================================================================
# P12a: deck c3 (card addendum 2026-11-22, C3 D1)
# =========================================================================
#
# Deck c3 = reactors/MSRE-OpenMC_c3/, the five files of the P11a c2-sa
# recipe byte for byte (Q70). The pins below are this module's: c2's
# geometry, the c2-sa materials of P11a (VARIANT_MATERIALS_SHA256), c0's
# settings, tallies and plots; they carry the card's G3 prefixes.

C3 = REACTORS/'MSRE-OpenMC_c3'
C3_SHA256 = {'geometry.xml': DECK_SHA256['c2']['geometry.xml'],
             'materials.xml': VARIANT_MATERIALS_SHA256['c2-sa'],
             'settings.xml': C0_SHA256['settings.xml'], 'tallies.xml': C0_SHA256['tallies.xml'],
             'plots.xml': C0_SHA256['plots.xml']}
C3_G3_PREFIX = {'geometry.xml': 'da785618', 'materials.xml': '6113a3ca', 'plots.xml': '01bf0ff8',
                'settings.xml': '46244e33', 'tallies.xml': 'c5253ec8'}      # card G3
C3_KIND = 'msre deck c3 record'


def _snapshot_c3() -> dict:
    """_snapshot with deck c3 (P12a: c0, c1, c2, c3 and the entries of reactors/)."""
    out = _snapshot()
    for p in sorted(C3.rglob('*')):
        out[str(p.relative_to(ROOT))] = _sha256(p) if p.is_file() else 'dir'
    return out


def test_p12a_c3_is_the_c2sa_recipe_bytes():
    """D1: deck c3 holds exactly the five file names, each at this module's
    pin (c2's geometry, the c2-sa materials, c0's settings, tallies and
    plots) and the card's G3 prefix; only materials.xml differs from c2."""
    assert sorted(p.name for p in C3.iterdir()) == sorted(DECK_FILES)
    for name in DECK_FILES:
        assert _sha256(C3/name) == C3_SHA256[name], name
        assert C3_SHA256[name].startswith(C3_G3_PREFIX[name]), name
    assert [n for n in DECK_FILES if _sha256(C3/n) != _sha256(DECKS['c2']/n)] == ['materials.xml']


def _gen_c3(out, record, extra=(), script=SCRIPT, cwd=None):
    return subprocess.run(
        [sys.executable, str(script), 'generate', '--variant', 'c3', *extra,
         *(('--out', str(out)) if out is not None else ()), '--record-dir', str(record)],
        cwd=str(cwd or ROOT), env=_clean_env(), capture_output=True, text=True, timeout=600)


@needs_openmc
def test_p12a_generate_c3_is_byte_identical(tmp_path):
    """D1: generate --variant c3 into tmp writes the committed deck c3 byte
    for byte and nothing else, its record (kind, recipe c2-sa, the P11a
    recipe record's sha256, the deck pins, the parents' pins, c0's status)
    and manifest; a second run writes the same deck and record bytes; the
    c2-sa variant generated beside it has the same five files (Q70); nothing
    under reactors/ changes (c0-c3)."""
    before = _snapshot_c3()
    runs = [_gen_c3(tmp_path/f'r{i}'/'deck', tmp_path/f'r{i}'/'rec') for i in (1, 2)]
    for p in runs:
        assert p.returncode == 0, p.stderr
    sa = _generate_variant('c2-sa', tmp_path/'00runs'/'sa'/'deck', tmp_path/'00runs'/'sa'/'rec')
    assert sa.returncode == 0, sa.stderr
    for i in (1, 2):
        d = tmp_path/f'r{i}'/'deck'
        assert sorted(p.name for p in d.iterdir()) == sorted(DECK_FILES)
        for name in DECK_FILES:
            assert (d/name).read_bytes() == (C3/name).read_bytes(), (i, name)
            assert (tmp_path/'00runs'/'sa'/'deck'/name).read_bytes() == (C3/name).read_bytes()
    r1 = (tmp_path/'r1'/'rec'/'corrections.json').read_bytes()
    assert r1 == (tmp_path/'r2'/'rec'/'corrections.json').read_bytes()
    rec = json.loads(r1)
    assert (rec['kind'], rec['version'], rec['variant'], rec['recipe']) == (C3_KIND, 1, 'c3',
                                                                           'c2-sa')
    assert rec['recipe_record_sha256'] == VARIANT_RECORD_SHA256['c2-sa']
    assert _sha256(tmp_path/'00runs'/'sa'/'rec'/'corrections.json') == VARIANT_RECORD_SHA256['c2-sa']
    assert rec['deck']['sha256'] == C3_SHA256 and rec['deck']['path'] == 'reactors/MSRE-OpenMC_c3'
    assert rec['deck']['unchanged_from_c2'] == [n for n in DECK_FILES if n != 'materials.xml']
    assert rec['parent']['c0']['sha256'] == C0_SHA256
    assert rec['parent']['c2']['sha256'] == {n: _sha256(DECKS['c2']/n) for n in DECK_FILES}
    assert "c0's status" in rec['status']
    man = json.loads((tmp_path/'r1'/'rec'/'manifest.json').read_text())
    assert man['deck_sha256'] == C3_SHA256 and man['dk1_before']['pass'] and man['dk1_after']['pass']
    assert man['record_sha256'] == _sha256(tmp_path/'r1'/'rec'/'corrections.json')
    assert _snapshot_c3() == before


def _tree_with_c3(tmp: Path) -> Path:
    """A scratch tree: the generator, c0 and c2 (the SV reference), and a
    committed-looking reactors/MSRE-OpenMC_c3 (the bytes of record)."""
    tree = tmp/'tree'
    (tree/'scripts').mkdir(parents=True)
    shutil.copy2(SCRIPT, tree/'scripts'/SCRIPT.name)
    for d in (C0, DECKS['c2'], C3):
        shutil.copytree(d, tree/'reactors'/d.name)
    return tree


@needs_openmc
@pytest.mark.parametrize('case', ['the default reactors/MSRE-OpenMC_c3', 'an empty --out',
                                  'a non-empty --out'])
def test_p12a_generate_c3_refuses_an_existing_out(tmp_path, case):
    """D1, M30: deck c3 is written once: the default --out (the committed
    directory, here in a scratch copy of the tree) or any existing --out is
    refused with exit 2 for that reason, before anything is written (no
    record, the deck bytes unchanged)."""
    tree = _tree_with_c3(tmp_path)
    script = tree/'scripts'/SCRIPT.name
    target = tree/'reactors'/'MSRE-OpenMC_c3'
    out = None
    if case != 'the default reactors/MSRE-OpenMC_c3':
        out = tmp_path/'out'
        out.mkdir()
        target = out
        if case == 'a non-empty --out':
            (out/'sentinel.txt').write_text('keep\n')
    before = {p.name: p.read_bytes() for p in target.iterdir()}
    rec = tmp_path/'rec'
    p = _gen_c3(out, rec, script=script, cwd=tmp_path)
    assert p.returncode == 2, (p.stdout, p.stderr)
    assert 'deck c3 is written once' in p.stderr, p.stderr
    assert {q.name: q.read_bytes() for q in target.iterdir()} == before
    assert not (rec/'corrections.json').exists() and not (rec/'manifest.json').exists()


@needs_openmc
@pytest.mark.parametrize('case', ['record dir under reactors', 'record dir inside --out',
                                  'rod tips moved'])
def test_p12a_generate_c3_other_refusals(tmp_path, case):
    """M30: the c3 record is never written under reactors/ nor inside --out;
    c3 keeps c2's rod state. Exit 2, no deck and no record written."""
    out = tmp_path/'deck'
    rec, extra = {'record dir under reactors': (tmp_path/'reactors'/'rec', ()),
                  'record dir inside --out': (out/'rec', ()),
                  'rod tips moved': (tmp_path/'rec', ('--rod-tips', '200', '200', '200'))}[case]
    before = _snapshot_c3()
    p = _gen_c3(out, rec, extra)
    assert p.returncode == 2, (case, p.stdout, p.stderr)
    assert not out.exists() and not (rec/'corrections.json').exists()
    assert _snapshot_c3() == before


@needs_openmc
@pytest.mark.parametrize('pin', ['materials.xml', 'geometry.xml', 'recipe record'])
def test_p12a_generate_c3_checks_its_pins(tmp_path, monkeypatch, pin):
    """M31: the generator refuses (exit 2, nothing written) when the recipe's
    bytes are not c3's pins: with one deck pin, or the recipe record's pin,
    replaced by another value in-process, the unchanged recipe no longer
    matches."""
    G = _load_generator()
    if pin == 'recipe record':
        monkeypatch.setattr(G, 'C3_RECIPE_RECORD_SHA256', '0' * 64)
    else:
        monkeypatch.setattr(G, 'C3_SHA256', dict(G.C3_SHA256, **{pin: '0' * 64}))
    out, rec = tmp_path/'deck', tmp_path/'rec'
    assert G.main(['generate', '--variant', 'c3', '--out', str(out), '--record-dir',
                   str(rec)]) == 2
    assert not out.exists() and not (rec/'corrections.json').exists()
    assert dict(_load_generator().C3_SHA256) == C3_SHA256        # the shipped pins are this module's


@needs_openmc
def test_p12a_check_c3(tmp_path):
    """check --record on a c3 record: the committed deck passes (DK1,
    regeneration of deck and record byte for byte, the c2-sa SV checks
    against c2; exit 0); a copy with one settings byte appended fails the
    regeneration (exit 1, check.json written with pass false)."""
    rec = tmp_path/'rec'
    assert _gen_c3(tmp_path/'deck', rec).returncode == 0
    p = subprocess.run([sys.executable, str(SCRIPT), 'check', '--record',
                        str(rec/'corrections.json'), '--check-dir', str(tmp_path/'chk')],
                       cwd=str(ROOT), env=_clean_env(), capture_output=True, text=True,
                       timeout=600)
    assert p.returncode == 0, p.stderr
    chk = json.loads((tmp_path/'chk'/'check.json').read_text())
    assert chk['pass'] is True and chk['verdicts'] == {'DK1': True, 'regeneration': True,
                                                      'SV': True}
    assert chk['deck_sha256'] == C3_SHA256
    bad = tmp_path/'bad'
    shutil.copytree(C3, bad)
    with open(bad/'settings.xml', 'a') as f:
        f.write('<!-- x -->\n')
    p = subprocess.run([sys.executable, str(SCRIPT), 'check', '--record',
                        str(rec/'corrections.json'), '--deck', str(bad), '--check-dir',
                        str(tmp_path/'chk2')], cwd=str(ROOT), env=_clean_env(),
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 1, p.stderr
    chk = json.loads((tmp_path/'chk2'/'check.json').read_text())
    assert chk['pass'] is False and chk['regeneration']['deck_equal_pins'] is False


def test_dk1_c0_unchanged_at_the_end():
    """DK1 after: c0 is still the deck of record when the module ends (the
    five files and nothing else, after the regeneration where it ran)."""
    assert sorted(p.name for p in C0.iterdir()) == sorted(DECK_FILES)
    for name in DECK_FILES:
        assert _sha256(C0/name) == C0_SHA256[name], name
