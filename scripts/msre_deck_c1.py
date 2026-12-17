"""Generate and check the corrected MSRE OpenMC decks c1 and c2 (card TASK-20261012-04, P0).

reactors/MSRE-OpenMC_c1/ is generated from reactors/MSRE-OpenMC_c0/ (the
owner's deck as committed in ba60ff0; its five sha256 are pinned below) by
the corrections CR1-CR7 of the card. It is a generated artifact: regenerate
it with this script, never edit it by hand. It carries c0's status: not
offered under MPL-2.0 until the deck's origin and terms are confirmed.

Modes (exit 0 pass, 1 a check fails or, for dt-debug-run, OpenMC returned
nonzero, 2 invalid input or any other error):

  generate      c0 -> the five deck files (--out, a fresh directory) and the
                corrections record (--record-dir: corrections.json, then
                manifest.json last); --variant c1 (default) or c2
  check         (alias: --check) the checks DK1-DK5 of a c1 deck against
                its corrections record (--check-dir, fresh: check.json, then
                manifest.json)
  dt-prepare    an OpenMC run directory on a deck: --kind debug (DT1) or
                eigen (DT2: the IFP tallies of tools/tfm_b.py)
  dt-debug-run  `openmc --geometry-debug` in a DT1 run directory
                (tools/tfm_b.py run passes no argument to OpenMC); the run
                record uses the tools/tfm_b.py provenance helpers. The
                record (dt_run_info.json, with OpenMC's return code) is
                written first; the mode then exits 0 if OpenMC returned 0
                and 1 otherwise (a signal included, e.g. -11). OpenMC gets
                the caller's environment without its GIT_* variables and
                with OPENMC_CROSS_SECTIONS set to the library.
  dt-record     the DT1 and DT2 readings and verdicts from the run
                directories (--out-dir, fresh)

Variants: c1 applies CR1-CR7 (TM-728 design values); c2 (owner decision
2026-10-13, "c0 salt + c1 fixes") applies CR2-CR7 and keeps c0's salt
exactly (composition with its fluorine deficit and U-234/U-236, density
2.3275 g/cm3) at 922.039 K; its geometry equals c1's, and its basket
mixture (CR5) holds the deck's own salt.

Salt variants of c2 (card addendum 2026-11-20, P11a): c2-sc (c2's salt with
the fluorine made stoichiometric, every other number density held), c2-sp
(CoreForge's default salt with its pre-fix mixing), c2-sa (the post-fix
default, the benchmark salt at criticality) and c2-sb (the post-fix mixing at
the ORNL nominal 65.0/29.2/5.0/0.8 mol%). Each differs from c2 in material
11 and in material 32 (CR5 rebuilt from the variant's salt) only; it is
written to a fresh --out under 00runs/ (never reactors/) with its record
(corrections.json, kind 'msre deck salt variant record', then manifest.json);
`check --record <its corrections.json> --deck <its directory>` regenerates it
byte for byte and runs SV2-SV6 against c2. The CoreForge recipe is
reproduced here (coreforge_salt), pinned by commit and sha256 locators.

Deck c3 (card addendum 2026-11-22, P12a): `generate --variant c3` writes the
c2-sa recipe's five files (sha256 pinned in C3_SHA256; the recipe record's
sha256 the P11a pin) once to reactors/MSRE-OpenMC_c3 (--out; refused when it
exists) with its record (--record-dir outside reactors/: corrections.json,
kind 'msre deck c3 record', then manifest.json); `check --record <its
corrections.json>` regenerates deck and record byte for byte and runs the
c2-sa SV checks against c2. c3 carries c0's status.

The corrections (sources: R. C. Robertson, "MSRE Design and Operations
Report, Part I", ORNL-TM-728, 1965; owner library, lit:msr/MSRE/):

  CR1  fuel salt (material 11): LiF-BeF2-ZrF4 65:29.1:5 (Table 2.1) with
       UF4 at the initial-critical 0.831 mol% (Table 5.4), the carrier
       scaled by (100 - 0.831)/(100 - 0.9); fluorine stoichiometric; Li-7
       and Zr isotopics as c0; U-235/U = 0.291/0.831, the rest U-238;
       2.14647 g/cm3 (134 lb/ft3, Table 2.1)
  CR2  922.039 K (1200 F) for every material inside and including the
       vessel (11, 15, 16, 17, 18, 21, 22, 26, 27); 28-31 stay at 300 K
  CR3  one explicit control rod in each of the three rod thimbles (the
       poison column of Table 5.4, c0's radii) over [z_tip, z_tip +
       150.774 cm], cut at the thimble top 237.846 cm; thimble gas elsewhere;
       c0's overlapping gas cells 5000, 5002 and 5003 removed; z_tip per rod
       (default 203.9365 cm for all three, owner question Q17)
  CR4  above the lattice top the rod thimbles are 2-in sched-40 INOR-8 pipe
       (r 2.62509-3.01625 cm, p. 107 and ASME B36.10M), so the parent
       cylinders 56618, 56652 and 56669 take r = 3.01625 cm
  CR5  the sample baskets in the fourth position (+5.08, -5.08) cm (Q18):
       r < 2.54 cm in the lattice is one homogenized INOR-8/graphite/salt
       material (id 32; pp. 80-83); above the lattice top the position is
       upper-head salt (cell 4299, universe 1337 and the 56635 exclusions
       removed)
  CR6  thermal shield fill (material 31): 50/50 by volume c0's steel
       (material 30) and water, 300 K (pp. 125-126)
  CR7  settings.xml, tallies.xml and plots.xml byte-identical to c0's;
       everything else as c0 (temperatures apart)

Geometry and materials are edited as XML elements (stdlib ElementTree) and
written by a serializer that reproduces c0's formatting byte for byte (it is
checked on c0 before any edit), so `diff c0 c1` shows only the corrected
elements. The mixtures (CR5, CR6) use atom densities from the openmc Python
API (Material.get_nuclide_atom_densities; openmc.data atomic masses). No
libopenmc is used except by OpenMC itself in the dt-* modes.

Usage (repository root, .venv python):

  .venv/bin/python scripts/msre_deck_c1.py generate \\
      --out reactors/MSRE-OpenMC_c1 --record-dir 00runs/tfm_msre/<date>/p0-r1
  .venv/bin/python scripts/msre_deck_c1.py generate --variant c2 \\
      --out reactors/MSRE-OpenMC_c2 --record-dir 00runs/tfm_msre/<date>/p0-r2
  .venv/bin/python scripts/msre_deck_c1.py --check \\
      --record 00runs/tfm_msre/<date>/p0-r1/corrections.json \\
      --check-dir 00runs/tfm_msre/<date>/p0-r1/check [--n-points 200000]
  (the record names the variant; the deck checked defaults to
  reactors/MSRE-OpenMC_<variant>)
  .venv/bin/python scripts/msre_deck_c1.py generate --variant c2-sa \\
      --out 00runs/tfm_msre/<date>/p11a-r1/decks/c2-sa \\
      --record-dir 00runs/tfm_msre/<date>/p11a-r1/records/c2-sa
  .venv/bin/python scripts/msre_deck_c1.py check \\
      --record 00runs/tfm_msre/<date>/p11a-r1/records/c2-sa/corrections.json \\
      --deck 00runs/tfm_msre/<date>/p11a-r1/decks/c2-sa \\
      --check-dir 00runs/tfm_msre/<date>/p11a-r1/checks/c2-sa
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
C0_DEFAULT = ROOT / 'reactors' / 'MSRE-OpenMC_c0'
C1_DEFAULT = ROOT / 'reactors' / 'MSRE-OpenMC_c1'
VARIANTS = ('c1', 'c2')


def deck_default(variant: str) -> Path:
    return ROOT / 'reactors' / f'MSRE-OpenMC_{variant}'

TASK, PHASE = 'TASK-20261012-04', 'P0'
RECORD_KIND = 'msre deck c1 corrections'
CHECK_KIND = 'msre deck c1 checks'
DT_KIND = 'msre deck c1 transport checks'
RECORD_VERSION = 1
LIT_TM728 = 'lit:msr/MSRE/MSRE Design and Op Report.pdf (ORNL-TM-728, R. C. Robertson, 1965)'

DECK_FILES = ('geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml', 'plots.xml')
COPIED_FILES = ('settings.xml', 'tallies.xml', 'plots.xml')          # CR7
C0_SHA256 = {                                                          # card D1 (ba60ff0)
    'geometry.xml': 'dc817ac08b2871b601b1fff4ba00d1ec915c2b3dd11987cdc352e389554c7799',
    'materials.xml': '347ba6195ab6a19415ef2b4b5d49393d3be324240ef4d767794cd5bf0ee72114',
    'settings.xml': '46244e33c59b9fb44563726a344a63adcf1b7408cdcca9bd8b67407bd04753d8',
    'tallies.xml': 'c5253ec838a9854c1ec83093b057623a73cb1d2d031eaeee88abf1e3a048adf1',
    'plots.xml': '01bf0ff8d8c16879728081b99b94dbc5a3e8cfd7e72e531d6842e72c838bde72',
}

INCH = 2.54

# ---- CR1: fuel salt (material 11)
SALT = 11
CARRIER_MOL = (('LiF', 65.0), ('BeF2', 29.1), ('ZrF4', 5.0))     # TM-728 Table 2.1
UF4_TABLE21 = 0.9                                                 # TM-728 Table 2.1
UF4_MOL = 0.831                                                   # Table 5.4, initial critical
U235_MOL = 0.291                                                  # Table 5.4, initial critical
SALT_DENSITY = '2.14647'                                          # 134 lb/ft3 (Table 2.1), g/cm3
SALT_NUCLIDES = ('Li6', 'Li7', 'F19', 'Be9', 'Zr90', 'Zr91', 'Zr92', 'Zr94', 'Zr96',
                 'U235', 'U238')
ZR_NUCLIDES = ('Zr90', 'Zr91', 'Zr92', 'Zr94', 'Zr96')

# ---- CR2: temperatures
T_VESSEL = '922.039'                         # 1200 F (TM-728 Table 2.1, Table 5.4)
T_EX_VESSEL = '300'
IN_VESSEL = (11, 15, 16, 17, 18, 21, 22, 26, 27)
EX_VESSEL = (28, 29, 30, 31)

# ---- CR3/CR4: rods and thimbles
LATTICE_TOP = 170.027                        # surface 2
THIMBLE_TOP = 237.846                        # surface 56614
THIMBLE_TOP_SURFACE = 56614
INCORE_THIMBLE_BOTTOM = 6.35                 # planes 25741, 30817, 25811 (6.349999999999994)
ROD_TIP_DEFAULT = 203.9365                   # c0's plane 60000 (rod 1), card Q17
POISON_LENGTH = 150.774                      # 59.36 in (TM-728 Table 5.4)
# rod column (TM-728 Table 5.4): elements 0.790 ID x 1.140 OD in with 0.020-in
# cladding, poison 0.84 ID x 1.08 OD in; inside 0.790 in and outside 1.140 in:
# thimble gas. (outer radius in cm, material) from the axis outwards.
ROD_LAYERS = ((0.790 / 2 * INCH, 18), ((0.790 / 2 + 0.020) * INCH, 17), (0.84 / 2 * INCH, 22),
              (1.08 / 2 * INCH, 21), ((1.140 / 2 - 0.020) * INCH, 22), (1.140 / 2 * INCH, 17))
ROD_GAS = 18
PIPE_R_IN, PIPE_R_IN_TXT = 2.067 / 2 * INCH, '2.62509'     # NPS 2 Sch 40: ID 2.067 in
PIPE_R_OUT, PIPE_R_OUT_TXT = 2.375 / 2 * INCH, '3.01625'   # OD 2.375 in
INOR8 = 16
PIPE_SURFACE = 60004
C0_THIMBLE_R = 2.54
INCORE_TUBE_R = 2.3749

# the three rods: c0's rod 1 is universe 1336 (plane 60000, cell 5000)
RODS = (
    {'rod': 1, 'center': (5.08, 5.08), 'universe': 1336, 'parent_cell': 4289,
     'parent_surface': 56618, 'radii': (56620, 56622, 56624, 56626, 56628, 56630, 56632, 56634),
     'cells': (4280, 4281, 4282, 4283, 4284, 4285, 4286, 4287, 4288), 'overlap_cell': 5000,
     'tip_surface': 60000, 'tip_new': False, 'top_surface': 60010,
     'incore': {'lattice_universe': 611, 'universe': 610, 'gas_cell': 1948, 'tube': 25808,
                'new_cells': (5010, 5011, 5012, 5013, 5014)}},
    {'rod': 2, 'center': (-5.08, -5.08), 'universe': 1338, 'parent_cell': 4309,
     'parent_surface': 56652, 'radii': (56654, 56656, 56658, 56660, 56662, 56664, 56666, 56668),
     'cells': (4300, 4301, 4302, 4303, 4304, 4305, 4306, 4307, 4308), 'overlap_cell': 5002,
     'tip_surface': 60002, 'tip_new': True, 'top_surface': 60011,
     'incore': {'lattice_universe': 724, 'universe': 723, 'gas_cell': 2325, 'tube': 30814,
                'new_cells': (5020, 5021, 5022, 5023, 5024)}},
    {'rod': 3, 'center': (-5.08, 5.08), 'universe': 1339, 'parent_cell': 4319,
     'parent_surface': 56669, 'radii': (56671, 56673, 56675, 56677, 56679, 56681, 56683, 56685),
     'cells': (4310, 4311, 4312, 4313, 4314, 4315, 4316, 4317, 4318), 'overlap_cell': 5003,
     'tip_surface': 60003, 'tip_new': True, 'top_surface': 60012,
     'incore': {'lattice_universe': 606, 'universe': 605, 'gas_cell': 1933, 'tube': 25738,
                'new_cells': (5030, 5031, 5032, 5033, 5034)}},
)
C0_ROD_MATERIALS = (18, 17, 22, 21, 22, 17, 18, 16, 16)   # cells in RODS[*]['cells'] order
C0_OVERLAP_REGIONS = {5000: '-56626 56624 -60000', 5001: '-56643 56641 -60001',
                      5002: '-56660 56658 -60001', 5003: '-56677 56675 -60001'}

# ---- CR5: sample baskets
BASKET = 32
BASKET_NAME = 'Sample_Baskets'
BASKET_CENTER = (5.08, -5.08)
BASKET_LATTICE_UNIVERSE = 729
BASKET_CELLS = {2336: ('11', '-30879', '727'), 2337: ('11', '-30881 30879', '727'),
                2340: ('18', '-30884', '728'), 2341: ('16', '-30886 30884', '728')}
BASKET_PARENT_CELL, BASKET_UNIVERSE, BASKET_SURFACE = 4299, 1337, 56635
BASKET_UNIVERSE_CELLS = (4290, 4291, 5001, 4292, 4293, 4294, 4295, 4296, 4297, 4298)
BASKET_UNIVERSE_SURFACES = (56637, 56639, 56641, 56643, 56645, 56647, 56649, 56651)
EXCLUSION_TERMS = {4320: ((' (-2 | 56614 | 56635)', 1),),
                   4322: ((' (-2 | 56614 | 56635)', 1),),
                   4324: ((' (-2 | 56614 | 56635)', 2), (' | (2 -56614 -56635)', 2))}
GRAPHITE = 15


def basket_fractions() -> dict:
    """Volume fractions of the homogenized baskets (TM-728 pp. 80-83, Fig. 5.8):
    three 120-degree baskets fill the 2-in position (radius 1 in); each holds
    four 0.250-in INOR-8 rods and five 0.250 x 0.470-in graphite bars; walls
    of 1/32-in INOR-8 plate, taken as the outer arc plus two radii per basket,
    perforations ignored; salt fills the rest."""
    circle = math.pi * 1.0 ** 2
    rods = 12 * math.pi * 0.125 ** 2
    walls = 3 * (2 * math.pi / 3 + 2 * 1.0) * (1 / 32)
    bars = 15 * 0.25 * 0.47
    f_inor = (rods + walls) / circle
    f_graph = bars / circle
    return {'inor8': f_inor, 'graphite': f_graph, 'salt': 1.0 - f_inor - f_graph}


BASKET_CARD_FRACTIONS = {'inor8': 0.30968, 'graphite': 0.56102, 'salt': 0.12930}

# ---- CR6: thermal shield fill
SHIELD, STEEL = 31, 30
SHIELD_FRACTIONS = {'steel': 0.5, 'water': 0.5}

# planner's rounded CR1 numbers (card P0 CR1), compared in the record only
CARD_SALT = {'mol': {'LiF': 65.04526, 'BeF2': 29.12026, 'ZrF4': 5.00348, 'UF4': 0.83100},
             'ao': {'Li7': 0.26373, 'Li6': 1.538e-5, 'Be9': 0.11808, 'F19': 0.59452,
                    'Zr': 0.020288, 'U235': 1.17994e-3, 'U238': 2.18957e-3},
             'atom_density': 0.076674}

SOURCES = {
    'CR1': 'ORNL-TM-728 Table 2.1 (p. 9, PDF 40): LiF (99.99+% Li-7) 65, BeF2 29.1, ZrF4 5, '
           'UF4 0.9 mol%, 134 lb/ft3 at 1200 F; Table 5.4 (pp. 101-102, PDF 137-138): initial '
           'critical U-235 0.291 and U 0.831 mol%',
    'CR2': 'ORNL-TM-728 Table 2.1 (p. 9, PDF 40) and Table 5.4 (p. 102, PDF 138): 1200 F',
    'CR3': 'ORNL-TM-728 Table 5.4 (pp. 101-102, PDF 137-138): poison elements and the 59.36-in '
           'poison section; rod state: card TASK-20261012-04 Q17 default (all three rods at '
           'z_tip = 203.9365 cm)',
    'CR4': 'ORNL-TM-728 p. 107 (PDF 143): 2-in sched-40 INOR-8 pipe; ASME B36.10M NPS 2 Sch 40 '
           '(OD 2.375 in, wall 0.154 in)',
    'CR5': 'ORNL-TM-728 Fig. 5.7 (p. 82, PDF 117) and pp. 80-83 (PDF 116-118, Fig. 5.8): three '
           'graphite and INOR-8 sample baskets; position: card Q18 default (+5.08, -5.08) cm',
    'CR6': 'ORNL-TM-728 pp. 125-126 (PDF 162-163): thermal shield 50 % iron, 50 % water',
    'CR7': 'card TASK-20261012-04 P0 CR7: settings, tallies and plots unchanged',
}
NOT_CORRECTED = (
    'gas densities at temperature (materials 18, 22 keep their c0 densities)',
    'the furnace-annulus air (material 28) at 300 K',
    'the rod hose, the thimble offset bends and the access nozzle',
    'the thermal shield outer plate (not added)',
)
SIMPLIFICATIONS = (
    'CR1: no U-234 or U-236 (no source; card Q16)',
    'CR4: the tubing-to-pipe change about 5 ft above the thimble bottom (z about 158.75 cm) is '
    'moved to the lattice top (170.027 cm); the in-core tubing is c0\'s',
    'CR4: the pipe shell is c0\'s cells 4287/4307/4317 (2.62509-2.7051 cm) and 4288/4308/4318 '
    '(INOR-8 beyond 2.7051 cm, clipped by the parent cylinder at 3.01625 cm)',
    'CR5: basket walls as the outer arc plus two radii each, perforations ignored; the '
    'homogenized material fills r < 2.54 cm over the whole lattice height [0, 170.027] cm',
    'CR6: the carbon steel balls take c0\'s stainless composition (material 30); material 31 '
    'also fills the top slab z > 255.626 cm of cell 4327, which takes the mixture too',
    'CR3: an inserted rod (z_tip < 170.027 cm) continues into the in-core thimble gas (cells '
    'added in the in-core universe); not used by the default rod state',
)


# ---- variant c2 (owner, 2026-10-13): c1's corrections CR2-CR7 with c0's salt kept
C2_NOT_APPLIED = {'CR1': "not applied: c0's salt kept (composition with its 0.61 % fluorine "
                         "deficit and U-234/U-236, density 2.3275 g/cm3), temperature 922.039 K "
                         "(CR2); owner decision 2026-10-13 ('c0 salt exactly, 922 K')"}
C2_NOT_CORRECTED = ("the fuel salt (CR1 not applied in c2): c0's composition, including its "
                    "0.61 % fluorine deficit and its U-234/U-236, and c0's density 2.3275 "
                    "g/cm3, at 922.039 K",)
C2_SHIELD_DECISION = ("CR6 everywhere material 31 is, the top slab z > 255.626 cm included "
                      "(owner decision 2026-10-13, 'Mix everywhere')")


class DeckError(ValueError):
    """Invalid input or a deck that is not the pinned c0 (exit 2)."""


def _require(cond, msg):
    if not cond:
        raise DeckError(msg)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dumps(obj) -> str:
    return json.dumps(obj, indent=1, sort_keys=False) + '\n'


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(text)
    tmp.replace(path)


def _fresh_dir(path: Path) -> Path:
    path = Path(path)
    _require(not path.exists() or (path.is_dir() and not any(path.iterdir())),
             f'{path} exists and is not empty; outputs are append-only, use a fresh directory')
    path.mkdir(parents=True, exist_ok=True)
    return path


def deck_sha256(deck: Path) -> dict:
    return {n: sha256(Path(deck) / n) for n in DECK_FILES}


def check_c0(c0_dir: Path) -> dict:
    """DK1: the five c0 files exist and carry the pinned sha256 of card D1."""
    got = {}
    for n in DECK_FILES:
        p = Path(c0_dir) / n
        got[n] = sha256(p) if p.is_file() else None
    bad = [n for n in DECK_FILES if got[n] != C0_SHA256[n]]
    return {'sha256': got, 'expected': dict(C0_SHA256), 'mismatch': bad, 'pass': not bad}


# ------------------------------------------------------------- XML I/O

def _esc_attr(v: str) -> str:
    return (v.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            .replace('"', '&quot;'))


def _esc_text(t: str) -> str:
    return t.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def _ser(el, indent: int, out: list) -> None:
    pad = '  ' * indent
    attrs = ''.join(f' {k}="{_esc_attr(v)}"' for k, v in el.attrib.items())
    children = list(el)
    if children:
        if el.text is not None and el.text.strip():
            raise DeckError(f'<{el.tag}> mixes text and children')
        out.append(f'{pad}<{el.tag}{attrs}>')
        for ch in children:
            _ser(ch, indent + 1, out)
        out.append(f'{pad}</{el.tag}>')
    elif el.text:
        out.append(f'{pad}<{el.tag}{attrs}>{_esc_text(el.text)}</{el.tag}>')
    else:
        out.append(f'{pad}<{el.tag}{attrs}/>')


def serialize(root, declaration: str) -> str:
    """c0's layout: the declaration line, two-space indentation, attributes in
    element order, `<tag a="v"/>` for empty elements, a final newline."""
    out = [declaration]
    _ser(root, 0, out)
    return '\n'.join(out) + '\n'


def read_xml(path: Path):
    text = Path(path).read_bytes().decode('utf-8')
    decl = text.split('\n', 1)[0]
    _require(decl.startswith('<?xml'), f'{path}: no XML declaration on the first line')
    return ET.fromstring(text.encode('utf-8')), decl, text


# --------------------------------------------------- canonical elements

def canon_material(el) -> dict:
    d = dict(el.attrib)
    nucs, sabs = [], []
    for ch in el:
        if ch.tag == 'density':
            d['density'] = dict(ch.attrib)
        elif ch.tag == 'nuclide':
            kind = 'ao' if 'ao' in ch.attrib else 'wo'
            _require(set(ch.attrib) == {'name', kind}, f'material {el.get("id")}: nuclide '
                     f'attributes {sorted(ch.attrib)}')
            nucs.append([ch.get('name'), kind, ch.get(kind)])
        elif ch.tag == 'sab':
            sabs.append(dict(ch.attrib))
        else:
            raise DeckError(f'material {el.get("id")}: unexpected <{ch.tag}>')
    d['nuclides'] = nucs
    d['sab'] = sabs
    return d


def canon_lattice(el) -> dict:
    d = dict(el.attrib)
    for ch in el:
        d[f'<{ch.tag}>'] = ch.text
    return d


def canon(kind: str, el) -> dict:
    if kind == 'material':
        return canon_material(el)
    if kind == 'lattice':
        return canon_lattice(el)
    return dict(el.attrib)


def deck_elements(geometry_root, materials_root) -> dict:
    """kind -> ordered {id: canonical element} of a deck."""
    out = {'cell': {}, 'surface': {}, 'lattice': {}, 'material': {}}
    for el in geometry_root:
        _require(el.tag in ('cell', 'surface', 'lattice'), f'unexpected <{el.tag}> in geometry')
        i = int(el.get('id'))
        _require(i not in out[el.tag], f'duplicate {el.tag} id {i}')
        out[el.tag][i] = canon(el.tag, el)
    for el in materials_root:
        _require(el.tag == 'material', f'unexpected <{el.tag}> in materials')
        i = int(el.get('id'))
        _require(i not in out['material'], f'duplicate material id {i}')
        out['material'][i] = canon('material', el)
    return out


class ChangeLog:
    """The corrections record's entries, keyed by (kind, id), in order."""

    def __init__(self):
        self.entries = {}

    def _entry(self, kind, eid, action):
        key = (kind, int(eid))
        e = self.entries.get(key)
        if e is None:
            e = {'kind': kind, 'id': int(eid), 'action': action}
            if action == 'changed':
                e['changes'] = {}
            self.entries[key] = e
        _require(e['action'] == action, f'{kind} {eid}: {e["action"]} and {action}')
        return e

    def changed(self, kind, eid, field, old, new, source):
        e = self._entry(kind, eid, 'changed')
        if field in e['changes']:
            e['changes'][field]['new'] = new
            if source not in e['changes'][field]['source']:
                e['changes'][field]['source'] += f', {source}'
        else:
            e['changes'][field] = {'old': old, 'new': new, 'source': source}

    def added(self, kind, eid, element, source):
        e = self._entry(kind, eid, 'added')
        e['element'], e['source'] = element, source

    def removed(self, kind, eid, element, source):
        e = self._entry(kind, eid, 'removed')
        e['element'], e['source'] = element, source

    def as_list(self) -> list:
        return [self.entries[k] for k in self.entries]


# ------------------------------------------------------------- generator

class Deck:
    """Index of the parsed c0 geometry and materials for in-place edits."""

    def __init__(self, groot, mroot):
        self.g, self.m = groot, mroot
        self.cells = {int(e.get('id')): e for e in groot if e.tag == 'cell'}
        self.surfaces = {int(e.get('id')): e for e in groot if e.tag == 'surface'}
        self.lattices = {int(e.get('id')): e for e in groot if e.tag == 'lattice'}
        self.materials = {int(e.get('id')): e for e in mroot}

    def remove_cell(self, cid, log, source):
        el = self.cells.pop(cid)
        log.removed('cell', cid, canon('cell', el), source)
        self.g.remove(el)

    def set_cell(self, cid, field, value, log, source):
        el = self.cells[cid]
        old = el.get(field)
        _require(old is not None, f'cell {cid} has no {field}')
        if old != value:
            el.set(field, value)
            log.changed('cell', cid, field, old, value, source)

    def set_surface(self, sid, field, value, log, source):
        el = self.surfaces[sid]
        old = el.get(field)
        if old != value:
            el.set(field, value)
            log.changed('surface', sid, field, old, value, source)

    def add_surface(self, sid, coeffs, stype, log, source):
        _require(sid not in self.surfaces, f'surface id {sid} already in use')
        el = ET.Element('surface', {'coeffs': coeffs, 'id': str(sid), 'type': stype})
        last = max(i for i, e in enumerate(self.g) if e.tag == 'surface')
        self.g.insert(last + 1, el)
        self.surfaces[sid] = el
        log.added('surface', sid, canon('surface', el), source)

    def add_cell_after(self, after_cid, cid, attrs, log, source):
        _require(cid not in self.cells, f'cell id {cid} already in use')
        el = ET.Element('cell', attrs)
        idx = next(i for i, e in enumerate(self.g) if e is self.cells[after_cid])
        self.g.insert(idx + 1, el)
        self.cells[cid] = el
        log.added('cell', cid, canon('cell', el), source)

    def referenced_surfaces(self) -> set:
        refs = set()
        for el in self.cells.values():
            r = el.get('region')
            if r:
                refs.update(int(t) for t in re.findall(r'\d+', r))
        return refs


def _quadric_radius(el) -> float:
    c = [float(x) for x in el.get('coeffs').split()]
    _require(el.get('type') == 'quadric' and len(c) == 10 and c[:2] == [1.0, 1.0]
             and all(x == 0.0 for x in c[2:9]) and c[9] < 0,
             f'surface {el.get("id")} is not a centred z-cylinder quadric')
    return math.sqrt(-c[9])


def _lattice_universe_at(lat, ix: int, iy: int) -> int:
    rows = lat.find('universes').text.split('\n')
    rows = [r.split() for r in rows if r.strip()]
    ny = len(rows)
    return int(rows[ny - 1 - iy][ix])


def verify_c0_structure(d: Deck) -> None:
    """The c0 elements every correction edits are the ones the corrections
    were written for (guards against editing the wrong element)."""
    for rod in RODS:
        u = str(rod['universe'])
        cx, cy = rod['center']
        par = d.cells[rod['parent_cell']]
        _require(par.get('fill') == u and par.get('universe') == '1340'
                 and par.get('region') == f'2 -56614 -{rod["parent_surface"]}'
                 and par.get('translation') == f'{cx} {cy} 0.0',
                 f'cell {rod["parent_cell"]} is not the thimble parent of universe {u}')
        ps = d.surfaces[rod['parent_surface']]
        _require(ps.get('type') == 'z-cylinder' and ps.get('coeffs') == f'{cx} {cy} 2.54',
                 f'surface {rod["parent_surface"]} is not the r = 2.54 cm thimble cylinder')
        for cid, mat in zip(rod['cells'], C0_ROD_MATERIALS):
            c = d.cells[cid]
            _require(c.get('universe') == u and c.get('material') == str(mat),
                     f'cell {cid}: universe {c.get("universe")} material {c.get("material")}')
        ov = d.cells[rod['overlap_cell']]
        _require(ov.get('universe') == u and ov.get('material') == '18'
                 and ov.get('region') == C0_OVERLAP_REGIONS[rod['overlap_cell']],
                 f'cell {rod["overlap_cell"]} is not c0\'s overlapping gas cell')
        _require(d.cells[rod['cells'][0]].get('region') == f'-{rod["radii"][0]}',
                 f'cell {rod["cells"][0]} is not the inner gas')
        radii = [_quadric_radius(d.surfaces[s]) for s in rod['radii']]
        want = [r for r, _ in ROD_LAYERS] + [C0_THIMBLE_R, 2.7051]
        _require(all(abs(a - b) < 1e-9 for a, b in zip(radii, want)),
                 f'rod {rod["rod"]} radii {radii} are not {want}')
        inc = rod['incore']
        gas = d.cells[inc['gas_cell']]
        _require(gas.get('universe') == str(inc['universe']) and gas.get('material') == '18'
                 and gas.get('region') == f'-{inc["tube"]}',
                 f'cell {inc["gas_cell"]} is not the in-core thimble gas')
        _require(abs(_quadric_radius(d.surfaces[inc['tube']]) - INCORE_TUBE_R) < 1e-9,
                 f'surface {inc["tube"]} is not the in-core tubing radius')
        fills = [c for c in d.cells.values() if c.get('universe') == str(inc['lattice_universe'])]
        _require(any(c.get('fill') == str(inc['universe']) for c in fills),
                 f'universe {inc["lattice_universe"]} does not hold universe {inc["universe"]}')
        lat = d.lattices[1334]
        ix = round((cx + 73.66) / 5.08 - 0.5)
        iy = round((cy + 73.66) / 5.08 - 0.5)
        _require(_lattice_universe_at(lat, ix, iy) == inc['lattice_universe'],
                 f'lattice element ({ix}, {iy}) is not universe {inc["lattice_universe"]}')
        _require(rod['top_surface'] not in d.surfaces, f'surface {rod["top_surface"]} in use')
        for cid in inc['new_cells']:
            _require(cid not in d.cells, f'cell id {cid} already in use')
        if rod['tip_new']:
            _require(rod['tip_surface'] not in d.surfaces, f'surface {rod["tip_surface"]} in use')
    s60000 = d.surfaces[60000]
    _require(s60000.get('type') == 'z-plane' and float(s60000.get('coeffs')) == ROD_TIP_DEFAULT,
             'surface 60000 is not the z = 203.9365 cm plane')
    _require(float(d.surfaces[THIMBLE_TOP_SURFACE].get('coeffs')) == THIMBLE_TOP,
             'surface 56614 is not z = 237.846 cm')
    _require(float(d.surfaces[2].get('coeffs')) == LATTICE_TOP, 'surface 2 is not z = 170.027')
    for cid, (mat, reg, uni) in BASKET_CELLS.items():
        c = d.cells[cid]
        _require((c.get('material'), c.get('region'), c.get('universe')) == (mat, reg, uni),
                 f'cell {cid} is not c0\'s basket-position cell')
    lat = d.lattices[1334]
    _require(_lattice_universe_at(lat, 15, 13) == BASKET_LATTICE_UNIVERSE,
             'lattice element (15, 13) is not universe 729')
    par = d.cells[BASKET_PARENT_CELL]
    _require(par.get('fill') == str(BASKET_UNIVERSE)
             and par.get('region') == f'2 -56614 -{BASKET_SURFACE}'
             and par.get('translation') == f'{BASKET_CENTER[0]} {BASKET_CENTER[1]} 0.0',
             'cell 4299 is not the basket-position thimble parent')
    in1337 = sorted(int(c.get('id')) for c in d.cells.values()
                    if c.get('universe') == str(BASKET_UNIVERSE))
    _require(in1337 == sorted(BASKET_UNIVERSE_CELLS), f'universe 1337 cells {in1337}')
    fills = [cid for cid, c in d.cells.items() if c.get('fill') == str(BASKET_UNIVERSE)]
    _require(fills == [BASKET_PARENT_CELL], f'universe 1337 filled by {fills}')
    for cid, terms in EXCLUSION_TERMS.items():
        r = d.cells[cid].get('region')
        for term, n in terms:
            _require(r.count(term) == n, f'cell {cid}: {term!r} occurs {r.count(term)} times')
        _require(r.count('56635') == sum(n for _, n in terms),
                 f'cell {cid}: unexpected references to 56635')
    for mid in IN_VESSEL + EX_VESSEL:
        _require(mid in d.materials, f'material {mid} missing')
    _require(BASKET not in d.materials, f'material id {BASKET} in use')
    _require(PIPE_SURFACE not in d.surfaces, f'surface {PIPE_SURFACE} in use')
    salt = canon_material(d.materials[SALT])
    _require([n[0] for n in salt['nuclides']] == ['Li6', 'Li7', 'F19', 'Be9', 'Zr90', 'Zr91',
                                                  'Zr92', 'Zr94', 'Zr96', 'U234', 'U235',
                                                  'U236', 'U238']
             and all(n[1] == 'ao' for n in salt['nuclides']), 'material 11 nuclides')
    shield = canon_material(d.materials[SHIELD])
    _require([n[0] for n in shield['nuclides']] == ['H1', 'H2', 'O16', 'O17']
             and [s['name'] for s in shield['sab']] == ['c_H_in_H2O'],
             'material 31 is not c0\'s water')
    _require(not d.materials[STEEL].findall('sab'), 'material 30 has an S(a,b) table')
    _require(abs(float(PIPE_R_IN_TXT) - PIPE_R_IN) < 1e-12
             and abs(float(PIPE_R_OUT_TXT) - PIPE_R_OUT) < 1e-12, 'pipe radii text')


def salt_composition(c0_salt: dict) -> dict:
    """CR1 arithmetic: mol%, atoms per 100 formula units, atom fractions."""
    ao = {n: float(v) for n, k, v in c0_salt['nuclides']}
    li = ao['Li6'] + ao['Li7']
    li_frac = {'Li6': ao['Li6'] / li, 'Li7': ao['Li7'] / li}
    zr = sum(ao[n] for n in ZR_NUCLIDES)
    zr_frac = {n: ao[n] / zr for n in ZR_NUCLIDES}
    scale = (100.0 - UF4_MOL) / (100.0 - UF4_TABLE21)
    mol = {name: x * scale for name, x in CARRIER_MOL}
    mol['UF4'] = UF4_MOL
    atoms = {'Li6': mol['LiF'] * li_frac['Li6'], 'Li7': mol['LiF'] * li_frac['Li7'],
             'F19': mol['LiF'] + 2 * mol['BeF2'] + 4 * mol['ZrF4'] + 4 * mol['UF4'],
             'Be9': mol['BeF2']}
    for n in ZR_NUCLIDES:
        atoms[n] = mol['ZrF4'] * zr_frac[n]
    atoms['U235'] = UF4_MOL * (U235_MOL / UF4_MOL)
    atoms['U238'] = UF4_MOL * ((UF4_MOL - U235_MOL) / UF4_MOL)
    total = sum(atoms[n] for n in SALT_NUCLIDES)
    fractions = {n: atoms[n] / total for n in SALT_NUCLIDES}
    return {'mol_percent': mol, 'carrier_scale': scale, 'li_fractions': li_frac,
            'zr_fractions': zr_frac, 'u235_over_u': U235_MOL / UF4_MOL,
            'atoms_per_100_formula_units': atoms, 'atom_fractions': fractions}


def _material_from_element(el):
    import openmc
    return openmc.Material.from_xml_element(el)


def atom_densities(el) -> dict:
    """nuclide -> atom/b-cm of a material element (openmc Python API)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')        # IDWarning: the same id parsed again
        mat = _material_from_element(el)
    return {k: float(v) for k, v in mat.get_nuclide_atom_densities().items()}


def mixture(parts) -> dict:
    """sum_i f_i N_i, nuclides in order of first appearance; parts = [(f, N)]."""
    out = {}
    for f, dens in parts:
        for n, v in dens.items():
            out[n] = out.get(n, 0.0) + f * v
    return out


def _set_children(mat_el, density_attrs, nuclides, sab_names):
    for ch in list(mat_el):
        mat_el.remove(ch)
    ET.SubElement(mat_el, 'density', density_attrs)
    for name, value in nuclides:
        ET.SubElement(mat_el, 'nuclide', {'ao': value, 'name': name})
    for s in sab_names:
        ET.SubElement(mat_el, 'sab', {'name': s})


def _material_change(log, mid, old: dict, new: dict, sources: dict):
    for field in [*new, *(f for f in old if f not in new)]:
        if old.get(field) != new.get(field):
            log.changed('material', mid, field, old.get(field), new.get(field),
                        sources.get(field, sources['*']))


def build_c1(c0_dir: Path, rod_tips, variant: str = 'c1') -> tuple[dict, dict]:
    """The five deck files (name -> text) and the corrections record (dict)
    of a variant: c1 (CR1-CR7) or c2 (CR2-CR7, c0's salt kept at 922.039 K).
    The c1 output does not depend on the c2 code path."""
    import openmc
    _require(variant in VARIANTS, f'variant {variant!r} is not one of {VARIANTS}')
    rod_tips = [float(z) for z in rod_tips]
    _require(len(rod_tips) == 3, 'three rod tips (rods 1, 2, 3) are required')
    for k, z in enumerate(rod_tips, 1):
        _require(math.isfinite(z) and INCORE_THIMBLE_BOTTOM <= z < THIMBLE_TOP,
                 f'rod {k} tip {z} cm outside [{INCORE_THIMBLE_BOTTOM}, {THIMBLE_TOP}) cm')
    dk1 = check_c0(c0_dir)
    _require(dk1['pass'], f'c0 files {dk1["mismatch"]} are not the pinned deck (card D1)')
    groot, gdecl, gtext = read_xml(Path(c0_dir) / 'geometry.xml')
    mroot, mdecl, mtext = read_xml(Path(c0_dir) / 'materials.xml')
    _require(serialize(groot, gdecl) == gtext and serialize(mroot, mdecl) == mtext,
             'the serializer does not reproduce c0 byte for byte')
    d = Deck(groot, mroot)
    verify_c0_structure(d)
    log = ChangeLog()

    # CR1 + CR2 on the salt (c2: CR2 only, c0's salt kept)
    salt_el = d.materials[SALT]
    old_salt = canon_material(salt_el)
    if variant == 'c1':
        comp = salt_composition(old_salt)
        salt_el.set('temperature', T_VESSEL)
        _set_children(salt_el, {'units': 'g/cm3', 'value': SALT_DENSITY},
                      [(n, repr(comp['atom_fractions'][n])) for n in SALT_NUCLIDES], [])
        _material_change(log, SALT, old_salt, canon_material(salt_el),
                         {'temperature': 'CR2', '*': 'CR1'})
    else:
        old_t = salt_el.get('temperature')
        salt_el.set('temperature', T_VESSEL)
        log.changed('material', SALT, 'temperature', old_t, T_VESSEL, 'CR2')
    # CR2 on the other in-vessel materials
    for mid in IN_VESSEL:
        if mid == SALT:
            continue
        el = d.materials[mid]
        old = el.get('temperature')
        _require(old is not None, f'material {mid} has no temperature')
        if old != T_VESSEL:
            el.set('temperature', T_VESSEL)
            log.changed('material', mid, 'temperature', old, T_VESSEL, 'CR2')
    for mid in EX_VESSEL:
        _require(float(d.materials[mid].get('temperature')) == float(T_EX_VESSEL),
                 f'material {mid} is not at 300 K in c0')
    # CR6: thermal shield fill
    shield_el = d.materials[SHIELD]
    old_shield = canon_material(shield_el)
    n_steel = atom_densities(d.materials[STEEL])
    n_water = atom_densities(shield_el)
    n_shield = mixture([(SHIELD_FRACTIONS['steel'], n_steel),
                        (SHIELD_FRACTIONS['water'], n_water)])
    sab = [s['name'] for s in old_shield['sab']]
    _set_children(shield_el, {'units': 'sum'}, [(n, repr(v)) for n, v in n_shield.items()], sab)
    _material_change(log, SHIELD, old_shield, canon_material(shield_el), {'*': 'CR6'})
    # CR5: basket material (after CR1: the deck's own salt, corrected in c1, c0's in c2)
    fr = basket_fractions()
    n_basket = mixture([(fr['inor8'], atom_densities(d.materials[INOR8])),
                        (fr['graphite'], atom_densities(d.materials[GRAPHITE])),
                        (fr['salt'], atom_densities(salt_el))])
    bas = ET.Element('material', {'depletable': 'true', 'id': str(BASKET), 'name': BASKET_NAME,
                                  'temperature': T_VESSEL})
    _set_children(bas, {'units': 'sum'}, [(n, repr(v)) for n, v in n_basket.items()],
                  ['c_Graphite'])
    mroot.append(bas)
    d.materials[BASKET] = bas
    log.added('material', BASKET, canon_material(bas), 'CR5, CR2')

    # CR3 + CR4: the rods and the thimble pipe (one pipe-bore cylinder, local
    # coordinates, shared by the three rod universes; added after the rod planes)
    rods_rec = []
    for rod, tip in zip(RODS, rod_tips):
        top = tip + POISON_LENGTH
        cut = top >= THIMBLE_TOP
        T = rod['tip_surface']
        if rod['tip_new']:
            d.add_surface(T, repr(tip), 'z-plane', log, 'CR3')
        elif float(d.surfaces[T].get('coeffs')) != tip:
            d.set_surface(T, 'coeffs', repr(tip), log, 'CR3')
        if cut:
            U = THIMBLE_TOP_SURFACE
        else:
            U = rod['top_surface']
            d.add_surface(U, repr(top), 'z-plane', log, 'CR3')
        s, c = rod['radii'], rod['cells']
        d.remove_cell(rod['overlap_cell'], log, 'CR3')
        for i in range(1, 6):          # cladding, He, poison, He, cladding over [tip, top]
            d.set_cell(c[i], 'region', f'-{s[i]} {s[i - 1]} {T} -{U}', log, 'CR3')
        d.set_cell(c[6], 'region', f'{s[0]} -{PIPE_SURFACE} ({s[5]} | -{T} | {U})', log,
                   'CR3, CR4')
        d.set_cell(c[7], 'region', f'{PIPE_SURFACE} -{s[7]}', log, 'CR4')
        cx, cy = rod['center']
        d.set_surface(rod['parent_surface'], 'coeffs', f'{cx} {cy} {PIPE_R_OUT_TXT}', log, 'CR4')
        inc = rod['incore']
        incore = tip < LATTICE_TOP
        if incore:                      # the rod reaches into the in-core thimble
            d.set_cell(inc['gas_cell'], 'region',
                       f'-{inc["tube"]} (-{s[0]} | {s[5]} | -{T} | {U})', log, 'CR3')
            after = inc['gas_cell']
            for i, cid in enumerate(inc['new_cells'], 1):
                mat = ROD_LAYERS[i][1]
                d.add_cell_after(after, cid, {'id': str(cid), 'material': str(mat),
                                              'region': f'-{s[i]} {s[i - 1]} {T} -{U}',
                                              'universe': str(inc['universe'])}, log, 'CR3')
                after = cid
        rods_rec.append({'rod': rod['rod'], 'center_cm': list(rod['center']),
                         'above_core_universe': rod['universe'],
                         'in_core_lattice_universe': inc['lattice_universe'],
                         'z_tip_cm': tip, 'z_top_cm': min(top, THIMBLE_TOP),
                         'cut_at_thimble_top': cut, 'tip_surface': T, 'top_surface': U,
                         'reaches_in_core': incore})
    d.add_surface(PIPE_SURFACE, f'0.0 0.0 {PIPE_R_IN_TXT}', 'z-cylinder', log, 'CR4')

    # CR5: the basket position
    for cid in BASKET_CELLS:
        d.set_cell(cid, 'material', str(BASKET), log, 'CR5')
    d.remove_cell(BASKET_PARENT_CELL, log, 'CR5')
    for cid in BASKET_UNIVERSE_CELLS:
        d.remove_cell(cid, log, 'CR5')
    for cid, terms in EXCLUSION_TERMS.items():
        r = d.cells[cid].get('region')
        for term, n in terms:
            r = r.replace(term, '')
        _require('56635' not in r, f'cell {cid} still references 56635')
        d.set_cell(cid, 'region', r, log, 'CR5')

    # surfaces left without a reference
    unref = sorted(set(d.surfaces) - d.referenced_surfaces())
    expected = sorted([60001, BASKET_SURFACE, *BASKET_UNIVERSE_SURFACES])
    _require(unref == expected, f'unreferenced surfaces {unref}, expected {expected}')
    for sid in unref:
        el = d.surfaces.pop(sid)
        log.removed('surface', sid, canon('surface', el),
                    'CR3, CR5' if sid == 60001 else 'CR5')
        groot.remove(el)

    files = {'geometry.xml': serialize(groot, gdecl), 'materials.xml': serialize(mroot, mdecl)}
    for n in COPIED_FILES:
        files[n] = (Path(c0_dir) / n).read_bytes().decode('utf-8')
    c1_sha = {n: hashlib.sha256(files[n].encode('utf-8')).hexdigest() for n in DECK_FILES}
    salt_N = atom_densities(salt_el)
    if variant == 'c1':
        card_ao = dict(CARD_SALT['ao'])
        zr_sum = sum(comp['atom_fractions'][n] for n in ZR_NUCLIDES)
        salt_derived = {**comp, 'density_g_cm3': float(SALT_DENSITY),
                 'density_source': '134 lb/ft3 = ' + repr(134 * 0.45359237 / 0.028316846592e3)
                                   + ' g/cm3, card value 2.14647',
                 'atom_density_per_b_cm': sum(salt_N.values()),
                 'card_rounded': CARD_SALT,
                 'card_rounded_max_abs_diff': {
                     'mol_percent': max(abs(comp['mol_percent'][k] - v)
                                        for k, v in CARD_SALT['mol'].items()),
                     'atom_fraction_rel': max(abs((zr_sum if k == 'Zr' else
                                                   comp['atom_fractions'][k]) / v - 1)
                                              for k, v in card_ao.items()),
                     'atom_density_rel': abs(sum(salt_N.values()) / CARD_SALT['atom_density']
                                             - 1)}}
    else:
        salt_derived = {'kept': "c0's material 11 (nuclides, atom fractions, density) "
                                'unchanged; temperature 922.039 K (CR2)',
                        'c0_reading': salt_reading(old_salt),
                        'density_g_cm3': float(old_salt['density']['value']),
                        'atom_density_per_b_cm': sum(salt_N.values())}
    derived = {
        'salt': salt_derived,
        'temperature_K': {'in_vessel': T_VESSEL, '1200F_exact_K': (1200 - 32) * 5 / 9 + 273.15,
                          'in_vessel_materials': list(IN_VESSEL) + [BASKET],
                          'ex_vessel': T_EX_VESSEL, 'ex_vessel_materials': list(EX_VESSEL)},
        'rods': rods_rec,
        'rod_layers_cm_material': [[r, m] for r, m in ROD_LAYERS],
        'poison_length_cm': POISON_LENGTH, 'poison_length_check_cm': 59.36 * INCH,
        'pipe_cm': {'r_in': PIPE_R_IN_TXT, 'r_out': PIPE_R_OUT_TXT},
        'basket': {'material': BASKET, 'center_cm': list(BASKET_CENTER), 'radius_cm': 2.54,
                   'z_cm': [0.0, LATTICE_TOP], 'volume_fractions': fr,
                   'card_rounded': BASKET_CARD_FRACTIONS,
                   'mixed_materials': {'inor8': INOR8, 'graphite': GRAPHITE, 'salt': SALT},
                   'sab': ['c_Graphite']},
        'shield': {'material': SHIELD, 'volume_fractions': SHIELD_FRACTIONS,
                   'mixed_materials': {'steel': STEEL, 'water': 'c0 material 31'}},
        'atomic_masses': f'openmc.data.atomic_mass (openmc {openmc.__version__})',
    }
    record = {
        'kind': RECORD_KIND, 'version': RECORD_VERSION, 'task': TASK, 'phase': PHASE,
        'status': 'not offered under MPL-2.0 until the deck origin and terms are confirmed '
                  '(owner, 2026-10-12); carries c0\'s status',
        'c0': {'path': 'reactors/MSRE-OpenMC_c0', 'commit': 'ba60ff0', 'sha256': dict(C0_SHA256)},
        'c1': {'path': 'reactors/MSRE-OpenMC_c1', 'sha256': c1_sha},
        'parameters': {'rod_tips_cm': rod_tips, 'basket_center_cm': list(BASKET_CENTER),
                       'owner_question_defaults': {
                           'Q16': 'TM-728 design values (CR1, CR2)' if variant == 'c1' else
                                  "c0's salt kept at 922.039 K (owner, 2026-10-13)",
                           'Q17': 'all three rods at z_tip = 203.9365 cm' if rod_tips ==
                                  [ROD_TIP_DEFAULT] * 3 else 'NOT the default rod state',
                           'Q18': 'sample baskets at (+5.08, -5.08) cm'}},
        'sources': {'reference': LIT_TM728, **SOURCES},
        'not_corrected': list(NOT_CORRECTED),
        'simplifications': list(SIMPLIFICATIONS),
        'derived': derived,
        'counts': {'c0': {'cells': 4331, 'surfaces': 16219, 'materials': 13},
                   'c1': {'cells': len(d.cells), 'surfaces': len(d.surfaces),
                          'materials': len(d.materials)}},
        'entries': log.as_list(),
    }
    if variant == 'c2':          # the c1 record is left exactly as it was
        out = {}
        for k, v in record.items():
            if k == 'c1':
                out['variant'] = 'c2'
                out['c2'] = {'path': 'reactors/MSRE-OpenMC_c2', 'sha256': c1_sha,
                             'sibling': 'reactors/MSRE-OpenMC_c1 (the design-value variant)'}
                out['not_applied'] = dict(C2_NOT_APPLIED)
            elif k == 'not_corrected':
                out[k] = list(C2_NOT_CORRECTED) + v
            elif k == 'simplifications':
                out[k] = [x for x in v if not x.startswith('CR1:')]
                out['owner_decisions'] = {'shield': C2_SHIELD_DECISION}
            elif k == 'counts':
                out[k] = {'c0': v['c0'], 'c2': v['c1']}
            else:
                out[k] = v
        record = out
    return files, record


def salt_reading(salt: dict) -> dict:
    """Stoichiometric reading of a salt's atom fractions (card D4): LiF, BeF2,
    ZrF4 and UF4 from the cations, fluorine over stoichiometric, U-235/U."""
    ao = {n: float(v) for n, k, v in salt['nuclides']}
    li = ao.get('Li6', 0.0) + ao.get('Li7', 0.0)
    be = ao.get('Be9', 0.0)
    zr = sum(ao.get(n, 0.0) for n in ZR_NUCLIDES)
    u = sum(ao.get(n, 0.0) for n in ('U234', 'U235', 'U236', 'U238'))
    cat = li + be + zr + u
    return {'mol_percent': {'LiF': 100 * li / cat, 'BeF2': 100 * be / cat,
                            'ZrF4': 100 * zr / cat, 'UF4': 100 * u / cat},
            'f_over_stoichiometric': ao.get('F19', 0.0) / (li + 2 * be + 4 * zr + 4 * u),
            'u235_over_u': ao.get('U235', 0.0) / u if u else None,
            'li7_over_li': ao.get('Li7', 0.0) / li if li else None}


# ------------------------------------------- salt variants of c2 (P11a)
#
# Card TASK-20261012-04, addendum 2026-11-20 (P11, B2-B3): four variants of
# deck c2 that differ from it in material 11 (the fuel salt) and in material 32
# (the CR5 basket mixture, rebuilt from the variant's salt) only. The CoreForge
# recipe (coreforge/materials/msre/salt.py, BSD-3-Clause) is reproduced below
# with the openmc Python API; CoreForge itself is not imported. Locators: the
# commits and the file sha256 in CF_PROVENANCE.

SALT_VARIANTS = ('c2-sc', 'c2-sp', 'c2-sa', 'c2-sb')
VARIANT_CARD_IDS = {'c2-sc': 'Sc', 'c2-sp': 'Sp', 'c2-sa': 'Sa', 'c2-sb': 'Sb'}
VARIANT_KIND = 'msre deck salt variant record'
VARIANT_CHECK_KIND = 'msre deck salt variant checks'
VARIANT_VERSION = 1
VARIANT_PHASE = 'P11a'
C2_SHA256 = {                       # reactors/MSRE-OpenMC_c2 (87def00; tools/tfm_msre.py DECK_PINS)
    'geometry.xml': 'da7856185cd9fed09bae01501087630d6ef19a74f8fed99adfc76a39ec80cefe',
    'materials.xml': 'fcd663ab63b985a2e07de040b4392cf3d27fc9d4cc5f2dac0722fd7d1f2d9518',
    'settings.xml': C0_SHA256['settings.xml'], 'tallies.xml': C0_SHA256['tallies.xml'],
    'plots.xml': C0_SHA256['plots.xml']}
C1_SHA256 = {                       # reactors/MSRE-OpenMC_c1 (b466266)
    'geometry.xml': C2_SHA256['geometry.xml'],
    'materials.xml': 'ef45aba3d6526d9cd4df7ab541079c3d8e1c539624e68ed05bbb91e9a090ef8f',
    'settings.xml': C0_SHA256['settings.xml'], 'tallies.xml': C0_SHA256['tallies.xml'],
    'plots.xml': C0_SHA256['plots.xml']}
DECK_PINS = {'c0': C0_SHA256, 'c1': C1_SHA256, 'c2': C2_SHA256}
C2_DEFAULT = ROOT / 'reactors' / 'MSRE-OpenMC_c2'
SALT13 = ('Li6', 'Li7', 'F19', 'Be9', 'Zr90', 'Zr91', 'Zr92', 'Zr94', 'Zr96',
          'U234', 'U235', 'U236', 'U238')
U_NUCLIDES = ('U234', 'U235', 'U236', 'U238')
COMPOUNDS = ('LiF', 'BeF2', 'ZrF4', 'UF4')
ATOMS_PER_FORMULA_UNIT = (2, 3, 5, 5)
CF_COMPOSITION = {'LiF': 0.6488, 'BeF2': 0.2927, 'ZrF4': 0.0506, 'UF4': 0.0079}   # salt.py:76
ORNL_NOMINAL = {'LiF': 0.650, 'BeF2': 0.292, 'ZrF4': 0.050, 'UF4': 0.008}        # OSTI 1617123 p. 2
CF_DENSITY = 2.3275                 # g/cm3, salt.py:75 (OSTI 1617123 Table 4.4)
CF_DENSITY_TXT = '2.3275'
CF_U235_WO = 31.355                 # wt% of U, salt.py:77 (OSTI 1617123 Table 3.3)
CF_LI7_WO = 99.995                  # wt% of Li, salt.py:78 (OSTI 1617123 Sec. 3.2)
CF_W234_PER_W235, CF_W236_PER_W235 = 0.0089, 0.0046   # salt.py:116-121 (VERAIn Sec. 3.3)
C0_U_FACTOR = 1.55                  # card SF1: c0 = pre-fix default, U x 1.55, the rest renormalized
CF_PROVENANCE = {
    'repository': 'CoreForge (UT Computational NE; BSD-3-Clause), evidence clone of '
                  'TASK-20261120-02 (HEAD 4c905098323686e7b22d8183358c958441545593)',
    'post_fix': {'commit': '22125fc2fab4f767733e41f43fe9bee94b0c178f',
                 'subject': 'Fix bug with MSRE salt mixing (#56)', 'date': '2026-09-24',
                 'file': 'coreforge/materials/msre/salt.py',
                 'blob': '1c1bcfbbba156c223de8dcdeddbd5ef692eba45b',
                 'sha256': '31ee10d7bef881e10e889f8c8f012f00495444073e18562b14000b14525a909e',
                 'locators': {'defaults': ':75-78', 'uranium_vector': ':116-121',
                              'post_fix_conversion': ':126-137', 'references': ':47-50'}},
    'pre_fix': {'commit': '760bc5065050a25f9887bc4c34d736b1ddc8cddf',
                'note': "22125fc's parent: compound mole fractions passed to "
                        "Material.mix_materials(..., 'ao') unchanged",
                'file': 'coreforge/materials/msre/salt.py',
                'blob': '057afe158b4adab5bb9ec0ca94cc55f80f21bbff',
                'sha256': '6aefe404c5cb9b13bf60c7e90b567cd1fba3a4d8be3fa07c82a425a18c2be9b1'},
    'unit_test': {'commit': '22125fc2fab4f767733e41f43fe9bee94b0c178f',
                  'file': 'test/unit/msre/test_materials.py', 'locator': ':29-33',
                  'blob': 'c14b852388c52abf40433c1b2b7f25614311bc66',
                  'sha256': '0094f540cce1ebbd46cfd82392f5b365d7296fef8d97f6872d9c8cf3ef4bf6fb'},
    'benchmark': 'M. Fratoni, D. Shen, G. Ilas, J. Powers, "Molten Salt Reactor Experiment '
                 'Benchmark Evaluation (Project 16-10240)", OSTI 1617123 (2020)'}
# number densities [atom/(b cm)] of the post-fix default at 2.3275 g/cm3
# (test/unit/msre/test_materials.py:29-33 at 22125fc; card SV3)
CF_TEST_NUMBER_DENSITIES = {
    'Li6': 1.275735187868613e-06, 'Li7': 0.021873764212173234, 'F19': 0.049502055565221276,
    'Be9': 0.009868717929396724, 'Zr90': 0.000877756207579554, 'Zr91': 0.00019141738870831094,
    'Zr92': 0.000292585402526518, 'Zr94': 0.0002965092883913052, 'Zr96': 4.776904531045193e-05,
    'U234': 7.529656447502962e-07, 'U235': 8.424186460334052e-05,
    'U236': 3.858682025989735e-07, 'U238': 0.00018097690879985385}
VARIANT_DEFINITIONS = {
    'c2-sc': "Sc: c2's material 11 with F-19 raised to stoichiometric (F = Li + 2 Be + 4 Zr + 4 U, "
             "number densities); every non-F number density equal to c2's (card Q60 default); "
             'the mass density written to hold them',
    'c2-sp': 'Sp: the CoreForge default salt with the pre-fix mixing (22125fc^: mole fractions '
             "as atom-fraction weights), 2.3275 g/cm3, no extra uranium",
    'c2-sa': 'Sa: the CoreForge default salt with the post-fix mixing (22125fc), 2.3275 g/cm3 '
             '(the benchmark composition at criticality, OSTI 1617123 Sec. 3.2)',
    'c2-sb': 'Sb: the post-fix mixing at the ORNL nominal LiF-BeF2-ZrF4-UF4 65.0/29.2/5.0/0.8 '
             'mol% (OSTI 1617123 p. 2), 2.3275 g/cm3, CoreForge isotopics'}
VARIANT_COMMON = ("geometry, settings, tallies, plots and every material but 11 and 32 as c2, "
                  "byte for byte; material 11 at 922.039 K with c2's attributes and nuclide "
                  "order; material 32 rebuilt by CR5 from the variant's salt; U isotopics "
                  "CoreForge's (31.355 wt% U-235, w234 = 0.0089 w235, w236 = 0.0046 w235) and "
                  'Li-7 99.995 wt% in every variant (card Q63 default)')
SV_TOL = {'SV2': 1e-15, 'SV3': 1e-12, 'SV4': 1e-12, 'SV5': 1e-12, 'SV6_non_salt': 1e-15,
          'SV6_salt': 1e-14}


# ------------------------------------------- deck c3 (P12a)
#
# Card TASK-20261012-04, addendum 2026-11-22 (P12, C2-C3; owner Q65-Q74 defaults, 2026-11-23):
# the deck of record from P12 is c3 = reactors/MSRE-OpenMC_c3/, the five files of the c2-sa
# recipe byte for byte (Q70: a copy of the P11a variant deck, not a new recipe). It is written
# once, to a directory that does not exist, with a record (corrections.json, kind 'msre deck c3
# record', then manifest.json) under a --record-dir outside reactors/.
C3_VARIANT = 'c3'
C3_RECIPE = 'c2-sa'
C3_KIND = 'msre deck c3 record'
C3_CHECK_KIND = 'msre deck c3 checks'
C3_VERSION = 1
C3_PHASE = 'P12a'
C3_DEFAULT = ROOT / 'reactors' / 'MSRE-OpenMC_c3'
C3_SHA256 = {                       # card G3: the P11a c2-sa deck (tools/tfm_msre.py DECK_PINS)
    'geometry.xml': C2_SHA256['geometry.xml'],
    'materials.xml': '6113a3ca96d0b05136e10607058063f4aa83614bec8048435f61916784207bfa',
    'settings.xml': C0_SHA256['settings.xml'], 'tallies.xml': C0_SHA256['tallies.xml'],
    'plots.xml': C0_SHA256['plots.xml']}
C3_RECIPE_RECORD_SHA256 = '100e576c61b1e6911aaec73fe7ba1506f4e0baa1bbe403b8b777520dd928ecb0'
DECK_PINS['c3'] = C3_SHA256
C3_ROLE = ('the deck of record from P12 (card addendum 2026-11-22, Q70): the c2-sa recipe, '
           'byte for byte the P11a variant deck; c2 stays the deck of record of P1-P11')


def variant_output_path(path, what: str) -> Path:
    """P11a: variant decks and records go to a path with a component '00runs'
    and none named 'reactors' (card B3: refuses reactors/)."""
    p = Path(path).resolve()
    _require('reactors' not in p.parts, f'{what} {p}: a salt variant is never written under '
             'reactors/')
    _require('00runs' in p.parts, f'{what} {p}: a salt variant is written under 00runs/ only')
    return p


def coreforge_salt(convention: str, composition: dict | None = None,
                   density: float = CF_DENSITY):
    """CoreForge's Salt() recipe (salt.py at 22125fc, 'post', or its parent,
    'pre'): LiF (Li-7 wt% enrichment), BeF2, ZrF4 from their formulas; U by
    weight from the U-235 wt% and the VERAIn U-234/U-236 rule; UF4 = U:F 1:4
    by atoms; the four compounds mixed by atom fractions: the mole fractions
    themselves (pre) or x_i n_i / sum_j x_j n_j, n = 2, 3, 5, 5 (post)."""
    import warnings
    import openmc
    _require(convention in ('pre', 'post'), f'convention {convention!r}')
    comp = dict(CF_COMPOSITION if composition is None else composition)
    _require(set(comp) <= set(COMPOUNDS) and all(v >= 0.0 for v in comp.values())
             and math.isclose(sum(comp.values()), 1.0), f'composition {comp}')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        lif = openmc.Material()
        lif.add_elements_from_formula('LiF', enrichment=CF_LI7_WO, enrichment_target='Li7',
                                      enrichment_type='wo')
        bef2 = openmc.Material()
        bef2.add_elements_from_formula('BeF2')
        zrf4 = openmc.Material()
        zrf4.add_elements_from_formula('ZrF4')
        us = []
        for n in U_NUCLIDES:
            m = openmc.Material()
            m.add_nuclide(n, 1.)
            us.append(m)
        w235 = CF_U235_WO / 100.
        w234 = CF_W234_PER_W235 * w235
        w236 = CF_W236_PER_W235 * w235
        w238 = 1. - w234 - w235 - w236
        u = openmc.Material.mix_materials(us, [w234, w235, w236, w238], 'wo')
        f = openmc.Material()
        f.add_element('F', 1.)
        uf4 = openmc.Material.mix_materials([u, f], [0.2, 0.8], 'ao')
        x = [comp[c] if c in comp else 0.0 for c in COMPOUNDS]
        if convention == 'post':
            a = [xi * n for xi, n in zip(x, ATOMS_PER_FORMULA_UNIT)]
            t = sum(a)
            x = [ai / t for ai in a]
        mat = openmc.Material.mix_materials([lif, bef2, zrf4, uf4], x, 'ao')
        mat.set_density('g/cm3', density)
    return mat


def _normalized(dens: dict) -> dict:
    t = sum(dens.values())
    return {k: v / t for k, v in dens.items()}


def _salt_elements(N: dict) -> dict:
    return {'Li': N['Li6'] + N['Li7'], 'Be': N['Be9'], 'Zr': sum(N[z] for z in ZR_NUCLIDES),
            'U': sum(N[u] for u in U_NUCLIDES), 'F': N['F19']}


def salt_numbers(N: dict) -> dict:
    """Readings of a salt from its number densities: metal shares, F over
    stoichiometric, atom density, mass density and U-235 wt% (openmc.data)."""
    import openmc.data
    e = _salt_elements(N)
    cat = e['Li'] + e['Be'] + e['Zr'] + e['U']
    f_st = e['Li'] + 2 * e['Be'] + 4 * e['Zr'] + 4 * e['U']
    mass = sum(v * openmc.data.atomic_mass(k) for k, v in N.items()) / openmc.data.AVOGADRO * 1e24
    return {'metal_shares': {'Li': e['Li'] / cat, 'Be': e['Be'] / cat, 'Zr': e['Zr'] / cat,
                             'U': e['U'] / cat},
            'f_over_stoichiometric': e['F'] / f_st, 'atom_density_per_b_cm': sum(N.values()),
            'mass_density_g_cm3': mass,
            'u235_wt_percent_of_salt': 100 * N['U235'] * openmc.data.atomic_mass('U235')
            / openmc.data.AVOGADRO * 1e24 / mass,
            'u235_number_density_per_b_cm': N['U235']}


def prefix_shares(composition: dict) -> dict:
    """SF3: metal shares of the pre-fix mixing, x_LiF/2 : x_BeF2/3 : x_ZrF4/5 :
    x_UF4/5, renormalized."""
    w = {m: composition[c] / n for m, c, n in zip(('Li', 'Be', 'Zr', 'U'), COMPOUNDS,
                                                  ATOMS_PER_FORMULA_UNIT)}
    t = sum(w.values())
    return {k: v / t for k, v in w.items()}


def variant_salt(variant: str, c2_salt_el) -> tuple[dict, list, dict]:
    """(density attributes, [(nuclide, ao text)], definition record) of the
    variant's material 11 (card B2; Q60 and Q63 defaults)."""
    import openmc
    _require(variant in SALT_VARIANTS, f'variant {variant!r} is not one of {SALT_VARIANTS}')
    if variant == 'c2-sc':
        N0 = atom_densities(c2_salt_el)
        _require(tuple(N0) == SALT13, f'c2 material 11 nuclides {tuple(N0)}')
        e = _salt_elements(N0)
        N = dict(N0)
        N['F19'] = e['Li'] + 2 * e['Be'] + 4 * e['Zr'] + 4 * e['U']
        f = _normalized(N)
        m = openmc.Material()
        for k in SALT13:
            m.add_nuclide(k, f[k], 'ao')
        m.set_density('atom/b-cm', sum(N.values()))
        rho = float(m.get_mass_density())
        dens = {'units': 'g/cm3', 'value': repr(rho)}
        info = {'base': "c2's material 11 number densities (openmc Python)",
                'f19_c2_per_b_cm': N0['F19'], 'f19_stoichiometric_per_b_cm': N['F19'],
                'mass_density_g_cm3': rho, 'mass_density_c2_g_cm3': float(CF_DENSITY_TXT),
                'rule': 'card Q60 default: every non-F number density held at c2\'s'}
    else:
        conv, comp = {'c2-sp': ('pre', CF_COMPOSITION), 'c2-sa': ('post', CF_COMPOSITION),
                      'c2-sb': ('post', ORNL_NOMINAL)}[variant]
        cf = coreforge_salt(conv, comp)
        N = {k: float(v) for k, v in cf.get_nuclide_atom_densities().items()}
        _require(tuple(N) == SALT13, f'CoreForge recipe nuclides {tuple(N)}')
        f = _normalized(N)
        dens = {'units': 'g/cm3', 'value': CF_DENSITY_TXT}
        info = {'recipe': 'coreforge_salt', 'convention': conv,
                'commit': CF_PROVENANCE['post_fix' if conv == 'post' else 'pre_fix']['commit'],
                'composition_mole_fractions': comp, 'density_g_cm3': CF_DENSITY,
                'u235_wt_percent_of_u': CF_U235_WO, 'li7_wt_percent_of_li': CF_LI7_WO,
                'w234_per_w235': CF_W234_PER_W235, 'w236_per_w235': CF_W236_PER_W235,
                'ao_definition': 'N_i / sum_j N_j of the recipe material '
                                 '(get_nuclide_atom_densities)'}
    return dens, [(k, repr(float(f[k]))) for k in SALT13], info


def build_variant(c0_dir: Path, variant: str) -> tuple[dict, dict]:
    """The five deck files and the variant record of a salt variant of c2:
    c2 is built by build_c1 (default rod tips) and must equal its pins; then
    material 11 takes the variant's salt and material 32 is rebuilt (CR5)."""
    import openmc
    _require(variant in SALT_VARIANTS, f'variant {variant!r} is not one of {SALT_VARIANTS}')
    c2_files, _ = build_c1(c0_dir, [ROD_TIP_DEFAULT] * 3, 'c2')
    c2_sha = {n: hashlib.sha256(c2_files[n].encode('utf-8')).hexdigest() for n in DECK_FILES}
    _require(c2_sha == C2_SHA256, f'the regenerated c2 differs from its pins: {c2_sha}')
    mtext = c2_files['materials.xml']
    mdecl = mtext.split('\n', 1)[0]
    mroot = ET.fromstring(mtext.encode('utf-8'))
    _require(serialize(mroot, mdecl) == mtext, 'the serializer does not reproduce c2 byte for byte')
    mats = {int(e.get('id')): e for e in mroot}
    salt_el, bas = mats[SALT], mats[BASKET]
    old_salt, old_bas = canon_material(salt_el), canon_material(bas)
    _require(salt_el.get('temperature') == T_VESSEL and bas.get('temperature') == T_VESSEL,
             'c2 materials 11 and 32 are not at 922.039 K')
    dens, nucs, info = variant_salt(variant, salt_el)
    _set_children(salt_el, dens, nucs, [])
    fr = basket_fractions()
    n_salt = atom_densities(salt_el)
    n_basket = mixture([(fr['inor8'], atom_densities(mats[INOR8])),
                        (fr['graphite'], atom_densities(mats[GRAPHITE])),
                        (fr['salt'], n_salt)])
    sab = [s['name'] for s in old_bas['sab']]
    _set_children(bas, {'units': 'sum'}, [(n, repr(v)) for n, v in n_basket.items()], sab)
    files = dict(c2_files)
    files['materials.xml'] = serialize(mroot, mdecl)
    sha = {n: hashlib.sha256(files[n].encode('utf-8')).hexdigest() for n in DECK_FILES}
    log = ChangeLog()
    _material_change(log, SALT, old_salt, canon_material(salt_el), {'*': 'P11 ' + variant})
    _material_change(log, BASKET, old_bas, canon_material(bas), {'*': 'CR5 (variant salt)'})
    record = {
        'kind': VARIANT_KIND, 'version': VARIANT_VERSION, 'task': TASK, 'phase': VARIANT_PHASE,
        'variant': variant, 'card_id': VARIANT_CARD_IDS[variant],
        'definition': VARIANT_DEFINITIONS[variant], 'common': VARIANT_COMMON,
        'status': 'derived from deck c2 (c0\'s status): not offered under MPL-2.0; never '
                  'committed (card Every phase, Licensing)',
        'parent': {'c2': {'path': 'reactors/MSRE-OpenMC_c2', 'sha256': dict(C2_SHA256)},
                   'c0': {'path': 'reactors/MSRE-OpenMC_c0', 'sha256': dict(C0_SHA256)}},
        'deck': {'sha256': sha,
                 'unchanged_from_c2': [n for n in DECK_FILES if sha[n] == C2_SHA256[n]]},
        'material_11': {'attributes': dict(salt_el.attrib), 'density': dens,
                        'nuclides': [[k, v] for k, v in nucs]},
        'salt': dict(info, number_densities_per_b_cm=n_salt, readings=salt_numbers(n_salt)),
        'material_32': {'volume_fractions': fr, 'salt_fraction': fr['salt'],
                        'mixed_materials': {'inor8': INOR8, 'graphite': GRAPHITE, 'salt': SALT}},
        'coreforge': CF_PROVENANCE,
        'atomic_masses': f'openmc.data.atomic_mass (openmc {openmc.__version__})',
        'entries': log.as_list()}
    return files, record


def _deck_texts(deck: Path) -> dict:
    return {n: (Path(deck) / n).read_bytes() for n in DECK_FILES}


def sv_checks(variant: str, deck: Path, c2_dir: Path = C2_DEFAULT) -> dict:
    """SV2-SV6 of card B3 on a written variant deck against deck c2 (the
    variant's items only: SV2 Sp, SV3 Sa, SV4 Sc, SV5 Sp/Sa/Sb, SV6 all)."""
    import openmc
    items = {}

    def item(sv, name, value, target, tol, kind='rel'):
        dev = abs(value - target) if kind == 'abs' else abs(value - target) / abs(target)
        items[f'{sv} {name}'] = {'criterion': sv, 'value': value, 'target': target,
                                 'deviation': dev, 'tolerance': tol, 'kind': kind,
                                 'pass': bool(dev <= tol)}

    def flag(sv, name, ok, value=None):
        items[f'{sv} {name}'] = {'criterion': sv, 'value': value, 'pass': bool(ok)}

    c2_sha = deck_sha256(c2_dir)
    flag('SV6', 'deck c2 at its pins', c2_sha == C2_SHA256, c2_sha)
    vt, ct = _deck_texts(deck), _deck_texts(c2_dir)
    for n in ('geometry.xml', 'settings.xml', 'tallies.xml', 'plots.xml'):
        flag('SV6', f'{n} byte-identical to c2', vt[n] == ct[n],
             hashlib.sha256(vt[n]).hexdigest())
    vroot, vdecl, vtext = read_xml(Path(deck) / 'materials.xml')
    croot, cdecl, ctext = read_xml(Path(c2_dir) / 'materials.xml')
    flag('SV6', 'serializer reproduces both materials.xml',
         serialize(vroot, vdecl) == vtext and serialize(croot, cdecl) == ctext)
    vm = {int(e.get('id')): e for e in vroot}
    cm = {int(e.get('id')): e for e in croot}
    flag('SV6', 'material ids and order as c2', list(vm) == list(cm), list(vm))
    if list(vm) != list(cm) or SALT not in vm or BASKET not in vm:
        return {'variant': variant, 'items': items, 'pass': False,
                'failed': [k for k, v in items.items() if not v['pass']]}
    import copy
    swapped = ET.fromstring(vtext.encode('utf-8'))
    for i, el in enumerate(list(swapped)):
        if int(el.get('id')) in (SALT, BASKET):
            swapped.remove(el)
            swapped.insert(i, copy.deepcopy(cm[int(el.get('id'))]))
    flag('SV6', 'materials.xml with c2 materials 11 and 32 equals c2 byte for byte',
         serialize(swapped, vdecl) == ctext)
    for mid in cm:
        if mid not in (SALT, BASKET):
            flag('SV6', f'material {mid} equals c2', canon_material(vm[mid]) == canon_material(cm[mid]))
    flag('SV6', 'temperatures as c2',
         all(vm[m].get('temperature') == cm[m].get('temperature') for m in cm),
         {m: vm[m].get('temperature') for m in vm})
    flag('SV6', 'material 11 attributes as c2', dict(vm[SALT].attrib) == dict(cm[SALT].attrib),
         dict(vm[SALT].attrib))
    s = canon_material(vm[SALT])
    flag('SV6', 'material 11 nuclides (c2 order, ao) and units g/cm3',
         [n[0] for n in s['nuclides']] == list(SALT13) and all(n[1] == 'ao' for n in s['nuclides'])
         and s['density'].get('units') == 'g/cm3' and not s['sab'], [n[0] for n in s['nuclides']])
    N = atom_densities(vm[SALT])
    N0 = atom_densities(cm[SALT])
    b, b0 = canon_material(vm[BASKET]), canon_material(cm[BASKET])
    flag('SV6', 'material 32 attributes, density, sab and nuclide order as c2',
         dict(vm[BASKET].attrib) == dict(cm[BASKET].attrib) and b['density'] == b0['density']
         and b['sab'] == b0['sab'] and [n[0] for n in b['nuclides']] == [n[0] for n in b0['nuclides']])
    fr = basket_fractions()
    flag('SV6', 'CR5 salt fraction 0.1292957219416082', fr['salt'] == 0.1292957219416082,
         fr['salt'])
    bv = {n: float(v) for n, k, v in b['nuclides']}
    bv0 = {n: float(v) for n, k, v in b0['nuclides']}
    non_salt = [n for n in bv0 if n not in SALT13]
    dev_ns = max(abs(bv.get(n, math.inf) - bv0[n]) / abs(bv0[n]) for n in non_salt)
    item('SV6', 'material 32 non-salt nuclides vs c2 (max rel)', dev_ns, 0.0,
         SV_TOL['SV6_non_salt'], 'abs')
    dev_s = max(abs(bv.get(n, math.inf) - 0.1292957219416082 * N[n])
                / abs(0.1292957219416082 * N[n]) for n in SALT13)
    item('SV6', 'material 32 salt part vs 0.1292957219416082 x N11 (max rel)', dev_s, 0.0,
         SV_TOL['SV6_salt'], 'abs')
    rd = salt_numbers(N)
    if variant == 'c2-sp':
        c0m, _, _ = read_xml(C0_DEFAULT / 'materials.xml')
        c0s = {n: float(v) for n, k, v in
               canon_material(next(e for e in c0m if e.get('id') == str(SALT)))['nuclides']}
        f = {n: float(v) for n, k, v in s['nuclides']}
        up = sum(f[u] for u in U_NUCLIDES)
        sc = (1.0 - C0_U_FACTOR * up) / (1.0 - up)
        g = {n: (C0_U_FACTOR if n in U_NUCLIDES else sc) * f[n] for n in SALT13}
        item('SV2', "pre-fix route U x 1.55 vs c0 material 11 ao (max rel)",
             max(abs(g[n] - c0s[n]) / abs(c0s[n]) for n in c0s), 0.0, SV_TOL['SV2'], 'abs')
        items['SV2 pre-fix route U x 1.55 vs c0 material 11 ao (max rel)'].update(
            u_factor=C0_U_FACTOR, s=sc, u_prefix=up, c0_nuclides=list(c0s) == list(SALT13))
    if variant == 'c2-sa':
        item('SV3', 'number densities vs coreforge test_materials.py:29-33 (max rel)',
             max(abs(N[n] - v) / abs(v) for n, v in CF_TEST_NUMBER_DENSITIES.items()), 0.0,
             SV_TOL['SV3'], 'abs')
        items['SV3 number densities vs coreforge test_materials.py:29-33 (max rel)'][
            'openmc_python'] = openmc.__version__
    if variant == 'c2-sc':
        item('SV4', 'non-F number densities vs c2 (max rel)',
             max(abs(N[n] - N0[n]) / abs(N0[n]) for n in SALT13 if n != 'F19'), 0.0,
             SV_TOL['SV4'], 'abs')
        item('SV4', 'F / F_stoich', rd['f_over_stoichiometric'], 1.0, SV_TOL['SV4'], 'abs')
    if variant in ('c2-sp', 'c2-sa', 'c2-sb'):
        target = {'c2-sp': prefix_shares(CF_COMPOSITION),
                  'c2-sa': {m: CF_COMPOSITION[c] for m, c in zip(('Li', 'Be', 'Zr', 'U'), COMPOUNDS)},
                  'c2-sb': {m: ORNL_NOMINAL[c] for m, c in zip(('Li', 'Be', 'Zr', 'U'), COMPOUNDS)}
                  }[variant]
        for m in ('Li', 'Be', 'Zr', 'U'):
            item('SV5', f'metal share {m}', rd['metal_shares'][m], target[m], SV_TOL['SV5'], 'abs')
        item('SV5', 'F / F_stoich', rd['f_over_stoichiometric'], 1.0, SV_TOL['SV5'], 'abs')
    return {'variant': variant, 'items': items, 'readings': rd,
            'failed': [k for k, v in items.items() if not v['pass']],
            'pass': all(v['pass'] for v in items.values())}


def write_c1(files: dict, record: dict, out_dir: Path, record_dir: Path) -> dict:
    record_dir = Path(record_dir)
    for n in ('corrections.json', 'manifest.json'):
        _require(not (record_dir / n).exists(), f'{record_dir / n} exists (append-only)')
    out_dir = _fresh_dir(out_dir)
    record_dir.mkdir(parents=True, exist_ok=True)
    for n in DECK_FILES:
        (out_dir / n).write_bytes(files[n].encode('utf-8'))
    for n in COPIED_FILES:
        _require(sha256(out_dir / n) == C0_SHA256[n], f'copy of {n} differs from c0')
    _write_atomic(record_dir / 'corrections.json', _dumps(record))
    return {n: sha256(out_dir / n) for n in DECK_FILES}


def cmd_generate(args) -> int:
    if args.variant in SALT_VARIANTS:
        return cmd_generate_variant(args)
    if args.variant == C3_VARIANT:
        return cmd_generate_c3(args)
    c0 = Path(args.c0)
    if args.out is None:
        args.out = str(deck_default(args.variant))
    pre = check_c0(c0)
    files, record = build_c1(c0, args.rod_tips, args.variant)
    written = write_c1(files, record, Path(args.out), Path(args.record_dir))
    _require(written == record[args.variant]['sha256'], 'written deck differs from the built one')
    post = check_c0(c0)
    _require(post['pass'], f'c0 changed during generation: {post["mismatch"]}')
    manifest = {'kind': RECORD_KIND + ' manifest', 'task': TASK, 'phase': PHASE,
                'generated': now(), 'host': platform.node(),
                'command': [sys.executable, *sys.argv],
                'script': {'path': str(Path(__file__).resolve()),
                           'sha256': sha256(Path(__file__).resolve())},
                'python': platform.python_version(), 'openmc_python': _openmc_version(),
                'c0_dir': str(c0.resolve()), 'out_dir': str(Path(args.out).resolve()),
                'dk1_before': pre, 'dk1_after': post, 'c1_sha256': written,
                'corrections_sha256': sha256(Path(args.record_dir) / 'corrections.json'),
                'n_entries': len(record['entries'])}
    _write_atomic(Path(args.record_dir) / 'manifest.json', _dumps(manifest))
    print(f'{args.variant} written to {args.out}; {len(record["entries"])} corrected elements; '
          f'record {Path(args.record_dir) / "corrections.json"}')
    return 0


def cmd_generate_variant(args) -> int:
    """P11a: a salt variant of c2 (--out and --record-dir fresh, under 00runs/)."""
    c0 = Path(args.c0)
    _require(args.out is not None, f'--variant {args.variant} needs --out (a fresh directory '
             'under 00runs/)')
    _require([float(z) for z in args.rod_tips] == [ROD_TIP_DEFAULT] * 3,
             'a salt variant keeps c2\'s rod state: --rod-tips is the default only')
    out = variant_output_path(args.out, '--out')
    rdir = variant_output_path(args.record_dir, '--record-dir')
    _require(out != rdir, '--out and --record-dir must differ')
    rdir = _fresh_dir(rdir)                   # an existing empty directory is accepted
    pre = check_c0(c0)
    files, record = build_variant(c0, args.variant)
    written = write_c1(files, record, out, rdir)
    _require(written == record['deck']['sha256'], 'written deck differs from the built one')
    post = check_c0(c0)
    _require(post['pass'], f'c0 changed during generation: {post["mismatch"]}')
    manifest = {'kind': VARIANT_KIND + ' manifest', 'task': TASK, 'phase': VARIANT_PHASE,
                'variant': args.variant, 'generated': now(), 'host': platform.node(),
                'command': [sys.executable, *sys.argv],
                'script': {'path': str(Path(__file__).resolve()),
                           'sha256': sha256(Path(__file__).resolve())},
                'python': platform.python_version(), 'openmc_python': _openmc_version(),
                'c0_dir': str(c0.resolve()), 'out_dir': str(out), 'dk1_before': pre,
                'dk1_after': post, 'deck_sha256': written,
                'record_sha256': sha256(rdir / 'corrections.json'),
                'n_entries': len(record['entries'])}
    _write_atomic(rdir / 'manifest.json', _dumps(manifest))
    print(f'{args.variant} ({record["card_id"]}) written to {out}; record '
          f'{rdir / "corrections.json"} (sha256 {manifest["record_sha256"]})')
    return 0


def _outside_reactors(path, what: str) -> Path:
    p = Path(path).resolve()
    _require('reactors' not in p.parts, f'{what} {p}: the c3 record is never written under '
             'reactors/')
    return p


def build_c3(c0_dir: Path) -> tuple[dict, dict]:
    """The five files of deck c3 (the c2-sa recipe of build_variant, its record's sha256 the
    P11a pin) and the c3 record, which embeds the recipe record."""
    files, vrec = build_variant(c0_dir, C3_RECIPE)
    sha = {n: hashlib.sha256(files[n].encode('utf-8')).hexdigest() for n in DECK_FILES}
    _require(sha == C3_SHA256, f'the c2-sa recipe gives {sha}, not the pins of c3 {C3_SHA256}')
    vtext = _dumps(vrec)
    vsha = hashlib.sha256(vtext.encode('utf-8')).hexdigest()
    _require(vsha == C3_RECIPE_RECORD_SHA256, f'the c2-sa recipe record has sha256 {vsha}, not '
             f'the P11a pin {C3_RECIPE_RECORD_SHA256}')
    record = {
        'kind': C3_KIND, 'version': C3_VERSION, 'task': TASK, 'phase': C3_PHASE,
        'variant': C3_VARIANT, 'role': C3_ROLE, 'recipe': C3_RECIPE,
        'recipe_record_sha256': vsha,
        'status': "c0's status (card Q70): derived from c0 through c2; not offered under "
                  'MPL-2.0 until the origin is confirmed (README, "License")',
        'deck': {'path': 'reactors/MSRE-OpenMC_c3', 'sha256': sha,
                 'unchanged_from_c2': [n for n in DECK_FILES if sha[n] == C2_SHA256[n]]},
        'parent': {'c2': {'path': 'reactors/MSRE-OpenMC_c2', 'sha256': dict(C2_SHA256)},
                   'c0': {'path': 'reactors/MSRE-OpenMC_c0', 'sha256': dict(C0_SHA256)}},
        'recipe_record': vrec}
    return files, record


def cmd_generate_c3(args) -> int:
    """P12a: deck c3 (--out, default reactors/MSRE-OpenMC_c3, must not exist) and its record
    (--record-dir, fresh, outside reactors/)."""
    c0 = Path(args.c0)
    out = Path(args.out) if args.out is not None else C3_DEFAULT
    _require(not out.exists(), f'--out {out} exists: deck c3 is written once, into a directory '
             'that does not exist')
    _require([float(z) for z in args.rod_tips] == [ROD_TIP_DEFAULT] * 3,
             "deck c3 keeps c2's rod state: --rod-tips is the default only")
    rdir = _outside_reactors(args.record_dir, '--record-dir')
    _require(rdir != out.resolve() and out.resolve() not in rdir.parents,
             '--record-dir must lie outside --out')
    pre = check_c0(c0)
    _require(pre['pass'], 'c0 is not the pinned deck (DK1 fails)')
    files, record = build_c3(c0)
    for n in ('corrections.json', 'manifest.json'):
        _require(not (rdir / n).exists(), f'{rdir / n} exists (append-only)')
    _fresh_dir(rdir)
    out.mkdir(parents=False)
    for n in DECK_FILES:
        (out / n).write_bytes(files[n].encode('utf-8'))
    written = {n: sha256(out / n) for n in DECK_FILES}
    _require(written == C3_SHA256, f'written deck c3 differs from its pins: {written}')
    _require(sorted(p.name for p in out.iterdir()) == sorted(DECK_FILES),
             f'{out} holds files beside the five deck files')
    _write_atomic(rdir / 'corrections.json', _dumps(record))
    post = check_c0(c0)
    _require(post['pass'], f'c0 changed during generation: {post["mismatch"]}')
    manifest = {'kind': C3_KIND + ' manifest', 'task': TASK, 'phase': C3_PHASE,
                'variant': C3_VARIANT, 'generated': now(), 'host': platform.node(),
                'command': [sys.executable, *sys.argv],
                'script': {'path': str(Path(__file__).resolve()),
                           'sha256': sha256(Path(__file__).resolve())},
                'python': platform.python_version(), 'openmc_python': _openmc_version(),
                'c0_dir': str(c0.resolve()), 'out_dir': str(out.resolve()), 'dk1_before': pre,
                'dk1_after': post, 'deck_sha256': written,
                'record_sha256': sha256(rdir / 'corrections.json')}
    _write_atomic(rdir / 'manifest.json', _dumps(manifest))
    print(f'c3 (the {C3_RECIPE} recipe) written to {out}; record {rdir / "corrections.json"} '
          f'(sha256 {manifest["record_sha256"]})')
    return 0


def _write_dk1_refusal(work: Path, out: dict, c0: Path, kind: str) -> int:
    """c0 is not the pinned deck (DK1 fails): nothing else is meaningful. As cmd_check:
    check.json and manifest.json with DK1_before false, the other checks not run, exit 1
    (TASK-20261124-03 M11)."""
    out['skipped'] = 'regeneration and SV not run: c0 is not the pinned deck (DK1 fails)'
    out['checks_run'] = ['DK1']
    out['DK1_after'] = check_c0(c0)
    out['DK1'] = {'pass': False}
    verdicts = {'DK1': False}
    out['verdicts'] = verdicts
    out['pass'] = False
    out['finished'] = now()
    _write_atomic(work / 'check.json', _dumps(out))
    _write_atomic(work / 'manifest.json', _dumps({
        'kind': kind + ' manifest', 'check_sha256': sha256(work / 'check.json'),
        'verdicts': verdicts, 'pass': False, 'written': now()}))
    print('DK1: FAIL (c0 is not the pinned deck; regeneration and SV not run)')
    return 1


def cmd_check_c3(args, record_path: Path, record: dict) -> int:
    """P12a: DK1, the regeneration of deck c3 (deck and record byte for byte) and the c2-sa
    recipe's SV checks against c2 (--deck, default reactors/MSRE-OpenMC_c3)."""
    deck = Path(args.c1) if args.c1 is not None else C3_DEFAULT
    c0 = Path(args.c0)
    work = _fresh_dir(_outside_reactors(args.check_dir, '--check-dir'))
    out = {'kind': C3_CHECK_KIND, 'task': TASK, 'phase': C3_PHASE, 'variant': C3_VARIANT,
           'started': now(), 'host': platform.node(), 'deck_dir': str(deck.resolve()),
           'record': {'path': str(record_path.resolve()), 'sha256': sha256(record_path)},
           'script': {'path': str(Path(__file__).resolve()),
                      'sha256': sha256(Path(__file__).resolve())},
           'openmc_python': _openmc_version()}
    out['DK1_before'] = check_c0(c0)
    if not out['DK1_before']['pass']:
        return _write_dk1_refusal(work, out, c0, C3_CHECK_KIND)
    out['deck_sha256'] = deck_sha256(deck)
    extra = sorted(p.name for p in deck.iterdir() if p.name not in DECK_FILES)
    files, rec2 = build_c3(c0)
    regen = {'deck_equal_pins': out['deck_sha256'] == C3_SHA256,
             'deck_equal_record': out['deck_sha256'] == record['deck']['sha256'],
             'no_extra_files': extra == [],
             'regenerated_deck_equal': all(files[n].encode('utf-8') == (deck / n).read_bytes()
                                           for n in DECK_FILES),
             'regenerated_record_equal': _dumps(rec2).encode('utf-8') == record_path.read_bytes()}
    regen['pass'] = all(regen.values())
    out['extra_files'] = extra
    out['regeneration'] = regen
    out['SV'] = sv_checks(C3_RECIPE, deck, Path(args.c2))
    out['DK1_after'] = check_c0(c0)
    verdicts = {'DK1': bool(out['DK1_before']['pass'] and out['DK1_after']['pass']),
                'regeneration': regen['pass'], 'SV': out['SV']['pass']}
    out['verdicts'] = verdicts
    out['pass'] = all(verdicts.values())
    out['finished'] = now()
    _write_atomic(work / 'check.json', _dumps(out))
    _write_atomic(work / 'manifest.json', _dumps({
        'kind': C3_CHECK_KIND + ' manifest', 'check_sha256': sha256(work / 'check.json'),
        'verdicts': verdicts, 'pass': out['pass'], 'written': now()}))
    for k, v in verdicts.items():
        print(f'{k}: {"pass" if v else "FAIL"}')
    for k in out['SV']['failed']:
        print(f'  failed: {k}')
    return 0 if out['pass'] else 1


def cmd_check_variant(args, record_path: Path, record: dict) -> int:
    """P11a: DK1, the regeneration (deck and record byte for byte) and SV2-SV6
    of a salt variant deck (--deck, default: none; required)."""
    variant = record.get('variant')
    _require(variant in SALT_VARIANTS, f'{record_path}: variant {variant!r}')
    _require(args.c1 is not None, 'checking a salt variant needs --deck (its directory)')
    deck, c0 = Path(args.c1), Path(args.c0)
    work = _fresh_dir(variant_output_path(args.check_dir, '--check-dir'))
    out = {'kind': VARIANT_CHECK_KIND, 'task': TASK, 'phase': VARIANT_PHASE, 'variant': variant,
           'started': now(), 'host': platform.node(), 'deck_dir': str(deck.resolve()),
           'record': {'path': str(record_path.resolve()), 'sha256': sha256(record_path)},
           'script': {'path': str(Path(__file__).resolve()),
                      'sha256': sha256(Path(__file__).resolve())},
           'openmc_python': _openmc_version()}
    out['DK1_before'] = check_c0(c0)
    if not out['DK1_before']['pass']:
        return _write_dk1_refusal(work, out, c0, VARIANT_CHECK_KIND)
    out['deck_sha256'] = deck_sha256(deck)
    files, rec2 = build_variant(c0, variant)
    regen = {'deck_equal_record': out['deck_sha256'] == record['deck']['sha256'],
             'regenerated_deck_equal': all(files[n].encode('utf-8') == (deck / n).read_bytes()
                                           for n in DECK_FILES),
             'regenerated_record_equal': _dumps(rec2).encode('utf-8') == record_path.read_bytes()}
    regen['pass'] = all(regen.values())
    out['regeneration'] = regen
    out['SV'] = sv_checks(variant, deck, Path(args.c2))
    out['DK1_after'] = check_c0(c0)
    verdicts = {'DK1': bool(out['DK1_before']['pass'] and out['DK1_after']['pass']),
                'regeneration': regen['pass'], 'SV': out['SV']['pass']}
    out['verdicts'] = verdicts
    out['pass'] = all(verdicts.values())
    out['finished'] = now()
    _write_atomic(work / 'check.json', _dumps(out))
    _write_atomic(work / 'manifest.json', _dumps({
        'kind': VARIANT_CHECK_KIND + ' manifest', 'check_sha256': sha256(work / 'check.json'),
        'verdicts': verdicts, 'pass': out['pass'], 'written': now()}))
    for k, v in verdicts.items():
        print(f'{k}: {"pass" if v else "FAIL"}')
    for k in out['SV']['failed']:
        print(f'  failed: {k}')
    return 0 if out['pass'] else 1


def _openmc_version():
    try:
        import openmc
        return openmc.__version__
    except Exception:          # noqa: BLE001
        return None


# ------------------------------------------------------------- DK2/DK3/DK4

def dk2(c1_dir: Path, record_path: Path, work: Path, c0_dir: Path, rod_tips,
        variant: str = 'c1') -> dict:
    runs = []
    for k in (1, 2):
        files, record = build_c1(c0_dir, rod_tips, variant)
        rd = work / f'regen{k}'
        write_c1(files, record, rd / 'deck', rd / 'record')
        runs.append(rd)
    names = list(DECK_FILES)
    out = {'regenerations': [str(r) for r in runs], 'files': {}}
    ok = True
    for n in names:
        a = (runs[0] / 'deck' / n).read_bytes()
        b = (runs[1] / 'deck' / n).read_bytes()
        c = (Path(c1_dir) / n).read_bytes() if (Path(c1_dir) / n).is_file() else None
        same = a == b and c is not None and a == c
        out['files'][n] = {'regen1_eq_regen2': a == b, 'regen_eq_committed': c == a,
                           'sha256_committed': hashlib.sha256(c).hexdigest() if c else None,
                           'sha256_regen': hashlib.sha256(a).hexdigest()}
        ok &= same
    ra = (runs[0] / 'record' / 'corrections.json').read_bytes()
    rb = (runs[1] / 'record' / 'corrections.json').read_bytes()
    rc = Path(record_path).read_bytes()
    out['record'] = {'regen1_eq_regen2': ra == rb, 'regen_eq_given': ra == rc}
    ok &= ra == rb == rc
    out['pass'] = bool(ok)
    return out


def dk3(c0_dir: Path, c1_dir: Path, record: dict) -> dict:
    g0, _, _ = read_xml(Path(c0_dir) / 'geometry.xml')
    m0, _, _ = read_xml(Path(c0_dir) / 'materials.xml')
    g1, _, _ = read_xml(Path(c1_dir) / 'geometry.xml')
    m1, _, _ = read_xml(Path(c1_dir) / 'materials.xml')
    e0, e1 = deck_elements(g0, m0), deck_elements(g1, m1)
    actual = {}
    for kind in e0:
        for i in set(e0[kind]) | set(e1[kind]):
            a, b = e0[kind].get(i), e1[kind].get(i)
            if a is None:
                actual[(kind, i)] = {'action': 'added', 'element': b}
            elif b is None:
                actual[(kind, i)] = {'action': 'removed', 'element': a}
            elif a != b:
                fields = {f: {'old': a.get(f), 'new': b.get(f)}
                          for f in sorted(set(a) | set(b)) if a.get(f) != b.get(f)}
                actual[(kind, i)] = {'action': 'changed', 'changes': fields}
    recorded = {(e['kind'], e['id']): e for e in record['entries']}
    problems = []
    for key in sorted(set(actual) | set(recorded)):
        a, r = actual.get(key), recorded.get(key)
        if a is None:
            problems.append(f'{key}: recorded {r["action"]} but unchanged')
            continue
        if r is None:
            problems.append(f'{key}: {a["action"]} but not in the record')
            continue
        if a['action'] != r['action']:
            problems.append(f'{key}: {a["action"]} but recorded {r["action"]}')
            continue
        if a['action'] == 'changed':
            fa, fr = a['changes'], r['changes']
            if set(fa) != set(fr):
                problems.append(f'{key}: fields {sorted(fa)} changed, recorded {sorted(fr)}')
            for f in set(fa) & set(fr):
                if fa[f]['old'] != fr[f]['old'] or fa[f]['new'] != fr[f]['new']:
                    problems.append(f'{key}: field {f} old/new differ from the record')
        elif a['element'] != r['element']:
            problems.append(f'{key}: {a["action"]} element differs from the record')
    order = {}
    for kind in e0:
        common = [i for i in e0[kind] if i in e1[kind]]
        common1 = [i for i in e1[kind] if i in e0[kind]]
        order[kind] = common == common1
        if not order[kind]:
            problems.append(f'{kind}: the order of the common elements changed')
    files = {}
    for n in COPIED_FILES:
        same = (Path(c0_dir) / n).read_bytes() == (Path(c1_dir) / n).read_bytes()
        files[n] = same
        if not same:
            problems.append(f'{n} differs from c0')
    by = Counter((k[0], v['action']) for k, v in actual.items())
    return {'n_actual': len(actual), 'n_recorded': len(recorded),
            'actual_by_kind_action': {f'{k} {a}': n for (k, a), n in sorted(by.items())},
            'common_order_preserved': order, 'files_byte_identical': files,
            'problems': problems, 'pass': not problems}


def _rel(a, b):
    return abs(a / b - 1.0)


def dk4(c0_dir: Path, c1_dir: Path, record: dict, variant: str = 'c1') -> dict:
    m0, _, _ = read_xml(Path(c0_dir) / 'materials.xml')
    m1, _, _ = read_xml(Path(c1_dir) / 'materials.xml')
    mats0 = {int(e.get('id')): e for e in m0}
    mats1 = {int(e.get('id')): e for e in m1}
    items = {}

    def item(name, value, target, tol, kind='rel'):
        dev = abs(value - target) if kind == 'abs' else _rel(value, target)
        items[name] = {'value': value, 'target': target, 'deviation': dev, 'tolerance': tol,
                       'kind': kind, 'pass': bool(dev <= tol)}

    s1 = canon_material(mats1[SALT])
    s0 = canon_material(mats0[SALT])
    if variant == 'c2':
        a = {k: v for k, v in s0.items() if k != 'temperature'}
        b = {k: v for k, v in s1.items() if k != 'temperature'}
        items['salt equals c0 except temperature'] = {
            'value': sorted(f for f in set(a) | set(b) if a.get(f) != b.get(f)),
            'target': [], 'pass': a == b}
        _dk4_common(items, item, mats0, mats1)
        reported = {'salt reading (c0 composition)': salt_reading(s1),
                    'salt atom density per b-cm': sum(atom_densities(mats1[SALT]).values())}
        return {'variant': variant, 'items': items, 'reported': reported,
                'failed': [k for k, v in items.items() if not v['pass']],
                'pass': all(v['pass'] for v in items.values())}
    names = [n[0] for n in s1['nuclides']]
    items['salt nuclides'] = {'value': names, 'target': list(SALT_NUCLIDES),
                              'pass': names == list(SALT_NUCLIDES)
                              and all(n[1] == 'ao' for n in s1['nuclides'])}
    ao = {n: float(v) for n, k, v in s1['nuclides']}
    ao0 = {n: float(v) for n, k, v in s0['nuclides']}
    li = ao.get('Li6', 0) + ao.get('Li7', 0)
    be = ao.get('Be9', 0)
    zr = sum(ao.get(n, 0) for n in ZR_NUCLIDES)
    u = ao.get('U235', 0) + ao.get('U238', 0) + ao.get('U234', 0) + ao.get('U236', 0)
    cations = li + be + zr + u
    scale = (100.0 - UF4_MOL) / (100.0 - UF4_TABLE21)
    targets = {'LiF': 65.0 * scale, 'BeF2': 29.1 * scale, 'ZrF4': 5.0 * scale, 'UF4': UF4_MOL}
    got = {'LiF': 100 * li / cations, 'BeF2': 100 * be / cations, 'ZrF4': 100 * zr / cations,
           'UF4': 100 * u / cations}
    for k in targets:
        item(f'mol% {k}', got[k], targets[k], 1e-9)
    item('F / stoichiometric', ao.get('F19', 0) / (li + 2 * be + 4 * zr + 4 * u), 1.0, 1e-12,
         'abs')
    item('U-235 / U', ao.get('U235', 0) / u, U235_MOL / UF4_MOL, 1e-12)
    item('Li-7 / Li (c0)', ao.get('Li7', 0) / li, ao0['Li7'] / (ao0['Li6'] + ao0['Li7']), 1e-12)
    zr0 = sum(ao0[n] for n in ZR_NUCLIDES)
    for n in ZR_NUCLIDES:
        item(f'{n} / Zr (c0)', ao.get(n, 0) / zr, ao0[n] / zr0, 1e-12)
    dens = s1.get('density', {})
    items['salt density'] = {'value': dens, 'target': {'units': 'g/cm3', 'value': SALT_DENSITY},
                             'pass': dens.get('units') == 'g/cm3'
                             and float(dens.get('value', 'nan')) == float(SALT_DENSITY)}
    _dk4_common(items, item, mats0, mats1)
    reported = {'salt atom fractions': {n: ao[n] for n in ao},
                'salt atom density per b-cm': sum(atom_densities(mats1[SALT]).values()),
                'card atom density': CARD_SALT['atom_density']}
    return {'items': items, 'reported': reported,
            'failed': [k for k, v in items.items() if not v['pass']],
            'pass': all(v['pass'] for v in items.values())}


def _dk4_common(items: dict, item, mats0: dict, mats1: dict) -> None:
    """DK4 items shared by c1 and c2: temperatures, basket and shield fractions."""
    for mid in list(IN_VESSEL) + [BASKET]:
        t = mats1[mid].get('temperature') if mid in mats1 else None
        items[f'temperature {mid}'] = {'value': t, 'target': T_VESSEL,
                                       'pass': t is not None and float(t) == float(T_VESSEL)}
    for mid in EX_VESSEL:
        t = mats1[mid].get('temperature') if mid in mats1 else None
        items[f'temperature {mid}'] = {'value': t, 'target': T_EX_VESSEL,
                                       'pass': t is not None and float(t) == float(T_EX_VESSEL)}
    import numpy as np
    fr = basket_fractions()
    if BASKET in mats1:
        nb = atom_densities(mats1[BASKET])
        comps = [atom_densities(mats1[INOR8]), atom_densities(mats1[GRAPHITE]),
                 atom_densities(mats1[SALT])]
        keys = sorted(set(nb) | set().union(*comps))
        A = np.array([[c.get(k, 0.0) for c in comps] for k in keys])
        y = np.array([nb.get(k, 0.0) for k in keys])
        f, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = float(np.abs(A @ f - y).max() / np.abs(y).max())
        for (name, tgt), val in zip(fr.items(), f):
            item(f'basket fraction {name}', float(val), tgt, 1e-9)
            item(f'basket fraction {name} vs card', tgt, BASKET_CARD_FRACTIONS[name], 5e-6, 'abs')
        item('basket lstsq residual', resid, 0.0, 1e-12, 'abs')
        items['basket sab'] = {'value': [s['name'] for s in canon_material(mats1[BASKET])['sab']],
                               'target': ['c_Graphite']}
        items['basket sab']['pass'] = items['basket sab']['value'] == ['c_Graphite']
    else:
        items['basket material'] = {'value': None, 'target': BASKET, 'pass': False}
    ns = atom_densities(mats1[SHIELD])
    comps = [atom_densities(mats1[STEEL]), atom_densities(mats0[SHIELD])]
    keys = sorted(set(ns) | set().union(*comps))
    A = np.array([[c.get(k, 0.0) for c in comps] for k in keys])
    y = np.array([ns.get(k, 0.0) for k in keys])
    f, *_ = np.linalg.lstsq(A, y, rcond=None)
    for (name, tgt), val in zip(SHIELD_FRACTIONS.items(), f):
        item(f'shield fraction {name}', float(val), tgt, 1e-9)
    item('shield lstsq residual', float(np.abs(A @ f - y).max() / np.abs(y).max()), 0.0, 1e-12,
         'abs')


# ------------------------------------------------------------------ DK5

MODEL_R, MODEL_Z = 156.21, (-89.814, 291.186)
CYL_R, CYL_Z = 3.1, (-25.0, THIMBLE_TOP)
POSITIONS = ((5.08, 5.08), (5.08, -5.08), (-5.08, -5.08), (-5.08, 5.08))
DK5_SEED, DK5_N = 20261012, 200000
DK5_BLOCKS = (('model', 100000, (0.0, MODEL_R), MODEL_Z, (0.0, 0.0)),
              *((f'cylinder {cx:+.2f} {cy:+.2f}', 20000, (0.0, CYL_R), CYL_Z, (cx, cy))
                for cx, cy in POSITIONS),
              ('downcomer', 10000, (71.12, 73.66), (0.0, LATTICE_TOP), (0.0, 0.0)),
              ('lower head', 5000, (0.0, 76.2), (-26.0, 0.0), (0.0, 0.0)),
              ('upper head', 5000, (0.0, 76.2), (LATTICE_TOP, 196.0), (0.0, 0.0)))
C0_OVERLAP_PAIRS = {(1336, (4283, 5000)), (1337, (4293, 5001)), (1338, (4303, 5002)),
                    (1339, (4313, 5003))}


def sample_points(n_total: int, seed: int):
    """The preregistered DK5 sample (card P0 DK5), blocks drawn in order."""
    import numpy as np
    rng = np.random.default_rng(seed)
    pts, labels = [], []
    for name, n, (r0, r1), (z0, z1), (cx, cy) in DK5_BLOCKS:
        m = max(1, int(round(n * n_total / DK5_N)))
        u = rng.random((m, 3))
        r = np.sqrt(r0 ** 2 + u[:, 0] * (r1 ** 2 - r0 ** 2))
        phi = 2 * math.pi * u[:, 1]
        z = z0 + u[:, 2] * (z1 - z0)
        pts.append(np.column_stack([cx + r * np.cos(phi), cy + r * np.sin(phi), z]))
        labels += [name] * m
    return np.vstack(pts), labels


class Locator:
    """Pure-Python point location on an OpenMC XML geometry (openmc Python
    API regions; no libopenmc). Every cell of each universe on the path is
    tested; the first in file order is followed (OpenMC's rule)."""

    def __init__(self, deck: Path):
        import warnings
        import openmc
        deck = Path(deck)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')    # IDWarning: c0 and c1 share ids
            mats = openmc.Materials.from_xml(str(deck / 'materials.xml'))
            geom = openmc.Geometry.from_xml(str(deck / 'geometry.xml'), mats)
        cells = geom.get_all_cells()
        groot = ET.parse(deck / 'geometry.xml').getroot()
        self.universe_cells = defaultdict(list)
        for el in groot.iter('cell'):
            cid = int(el.get('id'))
            c = cells[cid]
            ft = c.fill_type
            if ft == 'material':
                target = c.fill.id
            elif ft in ('universe', 'lattice'):
                target = c.fill.id
            elif ft == 'void':
                target = None
            else:
                raise DeckError(f'cell {cid}: fill type {ft} not supported')
            tr = tuple(float(x) for x in c.translation) if c.translation is not None else None
            self.universe_cells[int(el.get('universe', 0))].append((cid, c.region, ft, target, tr))
        self.root = geom.root_universe.id
        self.lattices = geom.get_all_lattices()

    def locate(self, p):
        """(material id or None, overlaps [(universe, cell ids)], hole universe or None)."""
        x, y, z = (float(v) for v in p)
        u = self.root
        overlaps = []
        for _ in range(32):
            hits = [e for e in self.universe_cells[u]
                    if e[1] is None or (x, y, z) in e[1]]
            if not hits:
                return None, overlaps, u
            if len(hits) > 1:
                overlaps.append((u, tuple(sorted(e[0] for e in hits))))
            cid, _, ft, target, tr = hits[0]
            if ft == 'material':
                return target, overlaps, None
            if ft == 'void':
                return None, overlaps, None
            if tr is not None:
                x, y, z = x - tr[0], y - tr[1], z - tr[2]
            if ft == 'universe':
                u = target
            else:
                lat = self.lattices[target]
                idx, loc = lat.find_element((x, y, z))
                if lat.is_valid_index(idx):
                    u = lat.get_universe(idx).id
                    x, y, z = loc
                else:
                    u = lat.outer.id
        raise DeckError(f'point {p}: more than 32 levels')


def rod_layer_material(r: float) -> int:
    for r_out, mat in ROD_LAYERS:
        if r < r_out:
            return mat
    return ROD_GAS


def prescription(p, rod_tips, c0_material):
    """(zone, expected c1 material) for a point in a corrected region (card P0
    CR3-CR6, written from the card, not from c1's XML), or (None, None)
    outside them. c0_material(point) gives c0's material id."""
    x, y, z = p
    for rod, tip in zip(RODS, rod_tips):
        cx, cy = rod['center']
        r = math.hypot(x - cx, y - cy)
        if r > CYL_R or not 0.0 < z <= THIMBLE_TOP:
            continue
        k = rod['rod']
        top = min(tip + POISON_LENGTH, THIMBLE_TOP)
        if z > LATTICE_TOP and r < PIPE_R_OUT:
            if r > PIPE_R_IN:
                return f'rod{k} pipe', INOR8
            if tip < z < top:
                return f'rod{k} column', rod_layer_material(r)
            return f'rod{k} gas', ROD_GAS
        if z < LATTICE_TOP and r < C0_THIMBLE_R and tip < z < top and z > INCORE_THIMBLE_BOTTOM \
                and ROD_LAYERS[0][0] < r < ROD_LAYERS[-1][0]:
            return f'rod{k} in-core column', rod_layer_material(r)
        return f'rod{k} cylinder (as c0)', c0_material(p)
    cx, cy = BASKET_CENTER
    r = math.hypot(x - cx, y - cy)
    if r <= CYL_R and 0.0 < z <= THIMBLE_TOP:
        if r < C0_THIMBLE_R and z < LATTICE_TOP:
            return 'basket in-core', BASKET
        if r < C0_THIMBLE_R and z > LATTICE_TOP:
            a = math.radians(45.0)
            q = (x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a), z)
            return 'basket above core (c0 at +45 deg)', c0_material(q)
        return 'basket cylinder (as c0)', c0_material(p)
    m0 = c0_material(p)
    if m0 == SHIELD:
        return 'thermal shield fill', SHIELD
    return None, None


def dk5(c0_dir: Path, c1_dir: Path, rod_tips, n_points: int, seed: int) -> dict:
    t0 = time.monotonic()
    pts, labels = sample_points(n_points, seed)
    loc0, loc1 = Locator(c0_dir), Locator(c1_dir)
    cache0 = {}

    def c0_material(q):
        key = tuple(q)
        if key not in cache0:
            cache0[key] = loc0.locate(q)[0]
        return cache0[key]

    ov0, ov1 = Counter(), Counter()
    holes0, holes1 = Counter(), Counter()
    zones = Counter()
    b_fail, c_fail = [], []
    b_n = 0
    for p, lab in zip(pts, labels):
        p = tuple(float(v) for v in p)
        m0, o0, h0 = loc0.locate(p)
        cache0[p] = m0
        m1, o1, h1 = loc1.locate(p)
        for o in o0:
            ov0[o] += 1
        for o in o1:
            ov1[o] += 1
        if h0 is not None:
            holes0[h0] += 1
        if h1 is not None:
            holes1[h1] += 1
        zone, want = prescription(p, rod_tips, c0_material)
        if zone is None:
            b_n += 1
            if m1 != m0:
                b_fail.append({'point': p, 'block': lab, 'c0': m0, 'c1': m1})
        else:
            zones[zone] += 1
            if m1 != want:
                c_fail.append({'point': p, 'block': lab, 'zone': zone, 'expected': want,
                               'c1': m1, 'c0': m0})
    pairs0 = {(u, ids) for (u, ids) in ov0}
    power = {'found': sorted([[u, list(ids), ov0[(u, ids)]] for (u, ids) in ov0]),
             'expected': sorted([[u, list(ids)] for u, ids in C0_OVERLAP_PAIRS]),
             'holes': sum(holes0.values())}
    power['pass'] = pairs0 == C0_OVERLAP_PAIRS and not holes0
    a = {'overlaps': sorted([[u, list(ids), n] for (u, ids), n in ov1.items()]),
         'holes': {str(u): n for u, n in holes1.items()}}
    a['pass'] = not ov1 and not holes1
    return {'seed': seed, 'n_points': int(len(pts)),
            'blocks': dict(Counter(labels)),
            'a_c1_no_overlap_no_hole': a,
            'b_outside_equal_c0': {'n_points': b_n, 'n_fail': len(b_fail), 'examples': b_fail[:20],
                                   'pass': not b_fail},
            'c_inside_prescribed': {'zones': dict(sorted(zones.items())), 'n_fail': len(c_fail),
                                    'examples': c_fail[:20], 'pass': not c_fail},
            'power_c0_overlaps': power,
            'wall_s': time.monotonic() - t0,
            'pass': bool(a['pass'] and not b_fail and not c_fail and power['pass'])}


def cmd_check(args) -> int:
    record_path = Path(args.record)
    record = json.loads(record_path.read_text())
    if record.get('kind') == VARIANT_KIND:
        _require(record.get('version') == VARIANT_VERSION, f'{record_path}: version '
                 f'{record.get("version")!r}')
        return cmd_check_variant(args, record_path, record)
    if record.get('kind') == C3_KIND:
        _require(record.get('version') == C3_VERSION, f'{record_path}: version '
                 f'{record.get("version")!r}')
        return cmd_check_c3(args, record_path, record)
    _require(record.get('kind') == RECORD_KIND and record.get('version') == RECORD_VERSION,
             f'{record_path} is not a {RECORD_KIND} record')
    variant = record.get('variant', 'c1')
    _require(variant in VARIANTS and variant in record, f'{record_path}: variant {variant!r}')
    c0 = Path(args.c0)
    c1 = Path(args.c1) if args.c1 is not None else deck_default(variant)
    work = _fresh_dir(Path(args.check_dir))
    rod_tips = record['parameters']['rod_tips_cm']
    started = now()
    out = {'kind': CHECK_KIND, 'task': TASK, 'phase': PHASE, 'variant': variant,
           'started': started,
           'host': platform.node(), 'c0_dir': str(c0.resolve()), 'c1_dir': str(c1.resolve()),
           'record': {'path': str(record_path.resolve()), 'sha256': sha256(record_path)},
           'script': {'path': str(Path(__file__).resolve()),
                      'sha256': sha256(Path(__file__).resolve())},
           'openmc_python': _openmc_version(), 'rod_tips_cm': rod_tips}
    out['DK1_before'] = check_c0(c0)
    out['c1_sha256'] = deck_sha256(c1)
    out['c1_sha256_equals_record'] = out['c1_sha256'] == record[variant]['sha256']
    checks = [c.strip() for c in args.only.split(',')] if args.only else \
        ['DK2', 'DK3', 'DK4', 'DK5']
    _require(set(checks) <= {'DK2', 'DK3', 'DK4', 'DK5'}, f'--only {args.only}')
    if not out['DK1_before']['pass']:      # not the pinned c0: nothing else is meaningful
        checks = []
        out['skipped'] = 'DK2-DK5 not run: c0 is not the pinned deck (DK1 fails)'
    out['checks_run'] = ['DK1', *checks]
    if 'DK2' in checks:
        out['DK2'] = dk2(c1, record_path, work, c0, rod_tips, variant)
    if 'DK3' in checks:
        out['DK3'] = dk3(c0, c1, record)
    if 'DK4' in checks:
        out['DK4'] = dk4(c0, c1, record, variant)
    if 'DK5' in checks:
        out['DK5'] = dk5(c0, c1, rod_tips, args.n_points, args.seed)
    out['DK1_after'] = check_c0(c0)
    out['DK1'] = {'pass': bool(out['DK1_before']['pass'] and out['DK1_after']['pass'])}
    verdicts = {k: out[k]['pass'] for k in ('DK1', 'DK2', 'DK3', 'DK4', 'DK5') if k in out}
    out['verdicts'] = verdicts
    out['pass'] = all(verdicts.values())
    out['finished'] = now()
    _write_atomic(work / 'check.json', _dumps(out))
    _write_atomic(work / 'manifest.json', _dumps({
        'kind': CHECK_KIND + ' manifest', 'check_sha256': sha256(work / 'check.json'),
        'verdicts': verdicts, 'pass': out['pass'], 'written': now()}))
    for k, v in verdicts.items():
        print(f'{k}: {"pass" if v else "FAIL"}')
    return 0 if out['pass'] else 1


# ------------------------------------------------------------- DT runs

DT_BUDGET = {'debug': {'particles': 5000, 'batches': 10, 'inactive': 5},
             'eigen': {'particles': 100000, 'batches': 150, 'inactive': 50}}
DT_TALLIES = ('ifp', 'ifp_dg', 'decay')        # tools/tfm_b.py EIGEN_TALLIES (global set)
BUILD_RECORD = ROOT / '00runs' / 'tfm_c' / '2026-10-08' / 'p7b2-build' / 'build_record.json'
LOST_PATTERNS = ('could not be located', 'Could not find the cell', "Couldn't find particle",
                 'Cannot reflect particle', 'Maximum number of lost particles')


def _tools():
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    import tfm_b as B            # noqa: E402  (unchanged tool of record)
    import tfm_c as C            # noqa: E402  (unchanged tool of record)
    import tfm_provenance as P   # noqa: E402
    return B, C, P


def cmd_dt_prepare(args) -> int:
    B, C, P = _tools()
    deck = Path(args.deck)
    out = _fresh_dir(Path(args.out_dir))
    budget = DT_BUDGET[args.kind]
    for n in ('geometry.xml', 'materials.xml'):
        shutil.copyfile(deck / n, out / n)
        _require(sha256(deck / n) == sha256(out / n), f'copy of {n} differs')
    values = {'particles': budget['particles'], 'batches': budget['batches'],
              'inactive': budget['inactive'], 'seed': int(args.seed)}
    if args.kind == 'eigen':
        values['ifp_n_generation'] = B.IFP_N_GENERATION
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / 'settings.xml'
        B._write_settings(deck / 'settings.xml', base, values)
        base_text = base.read_text()
    final = C.add_opt_in_line(base_text, C.OPT_IN_TEXT['on'])
    (out / 'settings.xml').write_text(final)
    one = C.one_element_check(base_text.encode(), final.encode(), C.OPT_IN_TEXT['on'])
    tallies = None
    if args.kind == 'eigen':
        tl = {}
        for name in DT_TALLIES:
            tid, mkey, kinds, scores, est, est_sp = B.EIGEN_TALLIES[name]
            _require(mkey is None, f'tally {name} is not global')
            filters = [{'type': 'DelayedGroup', 'id': B.DG_FILTER_ID,
                        'bins': list(range(1, B.DELAYED_FAMILIES + 1))} for k in kinds]
            _require(all(k == 'DelayedGroup' for k in kinds), f'tally {name} filters {kinds}')
            tl[name] = {'id': tid, 'filters': filters, 'scores': list(scores),
                        'estimator_xml': est, 'estimator_expected': est_sp}
        _, tobj = B.build_tallies({'meshes': {}, 'tallies': tl})
        tobj.export_to_xml(str(out / 'tallies.xml'))
        tallies = tl
    spec = {'kind': DT_KIND + ' run spec', 'task': TASK, 'phase': PHASE,
            'check': 'DT1 geometry debug' if args.kind == 'debug' else 'DT2 eigenvalue',
            'deck_dir': str(deck.resolve()), 'deck_sha256': deck_sha256(deck),
            'settings_additions': values, 'opt_in': {'element': C.OPT_IN_TAG, 'value': 'true',
                                                     'one_element_rule': one},
            'tallies': tallies, 'command': 'openmc --geometry-debug (dt-debug-run)'
            if args.kind == 'debug' else 'tools/tfm_b.py run',
            'inputs_sha256': {p.name: sha256(p) for p in sorted(out.iterdir())},
            'generated': now(), 'host': platform.node()}
    _require(one.get('text_rule', {}).get('pass'), 'the opt-in line rule fails')
    _write_atomic(out / 'dt_spec.json', _dumps(spec))
    print(f'{args.kind} run directory {out}')
    return 0


def cmd_dt_debug_run(args) -> int:
    B, C, P = _tools()
    run_dir = Path(args.run_dir).resolve()
    _require(Path(args.openmc_binary).is_absolute(), 'call OpenMC by its full path')
    binary = B.binary_provenance(args.openmc_binary)
    xs = P.cross_section_library(args.cross_sections, run_dir)
    old = [p.name for p in run_dir.iterdir() if p.name.startswith(('statepoint.', 'particle_'))
           or p.name in ('dt_run_info.json', 'run_stdout.log', 'summary.h5')]
    _require(not old, f'{run_dir} already holds run outputs {old}')
    inputs = {p.name: sha256(p) for p in sorted(run_dir.iterdir()) if p.suffix == '.xml'}
    cmd = [binary['path'], '--geometry-debug']
    started, t0 = now(), time.monotonic()
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env['OPENMC_CROSS_SECTIONS'] = xs['path']
    with open(run_dir / 'run_stdout.log', 'w') as log:
        rc = subprocess.run(cmd, cwd=run_dir, stdout=log, stderr=subprocess.STDOUT,
                            env=env).returncode
    info = {'tool': 'msre_deck_c1 dt-debug-run', 'run_dir': str(run_dir), 'command': cmd,
            'returncode': rc, 'started': started, 'finished': now(),
            'wall_time_s': time.monotonic() - t0, 'host': platform.node(),
            'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'),
            'OPENBLAS_NUM_THREADS': os.environ.get('OPENBLAS_NUM_THREADS'),
            'OPENMC_CROSS_SECTIONS': xs['path'], 'cross_sections': xs,
            'openmc_binary': binary, 'inputs_sha256': inputs,
            'outputs_sha256': {p.name: sha256(p) for p in sorted(run_dir.iterdir())
                               if p.suffix == '.h5'}}
    _write_atomic(run_dir / 'dt_run_info.json', _dumps(info))
    print(f'openmc --geometry-debug exited {rc}')
    return 0 if rc == 0 else 1


def _scan_log(path: Path) -> dict:
    text = path.read_text(errors='replace') if path.is_file() else ''
    lines = text.splitlines()
    overlaps = [ln.strip() for ln in lines if 'Overlapping cells detected' in ln]
    lost = [ln.strip() for ln in lines if any(p in ln for p in LOST_PATTERNS)]
    warnings = sorted(set(ln.strip() for ln in lines if 'WARNING' in ln))
    rates = {}
    for ln in lines:
        m = re.search(r'Calculation Rate \((inactive|active)\)\s*=\s*([0-9.eE+]+)', ln)
        if m:
            rates[m.group(1)] = float(m.group(2))
    return {'overlap_lines': overlaps, 'lost_lines': lost[:20], 'n_lost_lines': len(lost),
            'warnings': warnings[:50], 'rates_particles_per_s': rates,
            'n_lines': len(lines)}


def _overlap_check_counts(path: Path) -> dict:
    """OpenMC's end-of-run table of overlap checks per cell (geometry debug)
    and the cells it lists with fewer than 10 checks."""
    lines = path.read_text(errors='replace').splitlines() if path.is_file() else []
    counts, few, few_n, i = {}, [], None, 0
    while i < len(lines) and 'No. Overlap Checks' not in lines[i]:
        i += 1
    for ln in lines[i + 1:]:
        m = re.search(r'There were (\d+) cells with less than 10 overlap checks', ln)
        if m:
            few_n = int(m.group(1))
            continue
        if few_n is None:
            m = re.match(r'\s*(\d+)\s+(\d+)\s*$', ln)
            if m:
                counts[int(m.group(1))] = int(m.group(2))
        elif re.match(r'^\s*\d+(\s+\d+)*\s*$', ln):
            few += [int(t) for t in ln.split()]
        elif ln.strip():
            break
    return {'counts': counts, 'n_cells_lt10': few_n, 'cells_lt10': few}


def _pins(info: dict, C, build_record: Path) -> dict:
    pins = C.build_record_pins(build_record)
    got = C.binary_values(info.get('openmc_binary') or {})
    want = {k: pins[k] for k in C.BUILD_KEYS}
    xs = (info.get('cross_sections') or {}).get('sha256')
    rec = {'build': {'got': got, 'expected': want, 'equal': got == want},
           'cross_sections_sha256': xs, 'cross_sections_expected': C.XS_SHA256,
           'OMP_NUM_THREADS': info.get('OMP_NUM_THREADS'), 'threads_expected': C.RUN_THREADS,
           'host': info.get('host')}
    rec['pass'] = bool(got == want and xs == C.XS_SHA256
                       and info.get('OMP_NUM_THREADS') == C.RUN_THREADS)
    return rec


def _dt1(run_dir: Path, C, build_record: Path, arm: str, corrected=()) -> dict:
    info = json.loads((run_dir / 'dt_run_info.json').read_text())
    scan = _scan_log(run_dir / 'run_stdout.log')
    particles = sorted(p.name for p in run_dir.glob('particle_*.h5'))
    rec = {'run_dir': str(run_dir), 'returncode': info['returncode'],
           'wall_time_s': info['wall_time_s'], 'pins': _pins(info, C, build_record),
           'log': scan, 'particle_restart_files': particles,
           'spec': json.loads((run_dir / 'dt_spec.json').read_text())['settings_additions']}
    lost = scan['n_lost_lines'] + len(particles)
    rec['lost_particles'] = lost
    oc = _overlap_check_counts(run_dir / 'run_stdout.log')
    rec['overlap_checks'] = {'n_cells_tabulated': len(oc['counts']),
                             'n_cells_lt10': oc['n_cells_lt10'],
                             'cells_lt10': oc['cells_lt10']}
    if corrected:
        rec['overlap_checks']['corrected_cells'] = {
            str(c): oc['counts'].get(c, 0 if c in oc['cells_lt10'] else None) for c in corrected}
        rec['overlap_checks']['corrected_cells_lt10'] = [c for c in corrected
                                                         if c in oc['cells_lt10']]
    if arm == 'c1':
        rec['pass'] = bool(info['returncode'] == 0 and not scan['overlap_lines'] and lost == 0
                           and rec['pins']['pass'])
    else:
        named = []
        for ln in scan['overlap_lines']:
            m = re.search(r'Overlapping cells detected: (\d+), (\d+) on universe (\d+)', ln)
            if m:
                named.append((int(m.group(3)), tuple(sorted((int(m.group(1)),
                                                             int(m.group(2)))))))
        rec['overlaps_named'] = [[u, list(ids)] for u, ids in named]
        rec['power'] = ('power: OpenMC stopped on a D7 overlap'
                        if info['returncode'] != 0 and named
                        and all(n in C0_OVERLAP_PAIRS for n in named)
                        else 'without power (DK5 is the overlap check of record)')
        rec['pass'] = bool(rec['pins']['pass'])
    return rec


def _dt2(run_dir: Path, C, build_record: Path, arm: str, label: str = 'c1') -> dict:
    import openmc
    info = json.loads((run_dir / 'run_info.json').read_text())
    sps = sorted(run_dir.glob('statepoint.*.h5'))
    _require(sps, f'{run_dir}: no statepoint')
    sp_path = sps[-1]
    vals = C.statepoint_values(sp_path)
    with openmc.StatePoint(str(sp_path)) as sp:
        gt = {(r['name'].decode() if isinstance(r['name'], bytes) else str(r['name'])):
              [float(r['mean']), float(r['std_dev'])] for r in sp.global_tallies}
        t = sp.get_tally(name='ifp')
        ifp_sd = {sc: [float(t.get_values(scores=[sc], value='mean').ravel()[0]),
                       float(t.get_values(scores=[sc], value='std_dev').ravel()[0])]
                  for sc in ('ifp-time-numerator', 'ifp-beta-numerator', 'ifp-denominator')}
        n_real = int(sp.n_realizations)
        n_batches = int(sp.n_batches)
        n_inactive = int(sp.n_inactive)
        n_particles = int(sp.n_particles)
    scan = _scan_log(run_dir / 'run_stdout.log')
    particles = sorted(p.name for p in run_dir.glob('particle_*.h5'))
    k, ksd = vals['k_combined']
    rec = {'run_dir': str(run_dir), 'statepoint': {'name': sp_path.name,
                                                   'sha256': sha256(sp_path)},
           'returncode': info['returncode'], 'wall_time_s': info['wall_time_s'],
           'pins': _pins(info, C, build_record),
           'k_combined': [k, ksd], 'beta_eff': vals['beta_eff'],
           'lambda_eff_s': vals['lambda_eff_s'], 'ifp': vals['ifp'],
           'opt_in_attribute': vals['opt_in_attribute'],
           'leakage': gt['leakage'], 'global_tallies': gt,
           'n_realizations': n_real, 'batches': n_batches, 'inactive': n_inactive,
           'particles': n_particles, 'log': scan, 'particle_restart_files': particles,
           'definitions': vals['definitions']}
    rec['lost_particles'] = scan['n_lost_lines'] + len(particles)
    rel = {sc: v[1] / v[0] for sc, v in ifp_sd.items()}
    rec['ifp_tally_mean_sd'] = ifp_sd
    rec['ifp_sd_first_order'] = {
        'beta_eff': vals['beta_eff'] * math.hypot(rel['ifp-beta-numerator'],
                                                  rel['ifp-denominator']),
        'lambda_eff_s': vals['lambda_eff_s'] * math.sqrt(
            rel['ifp-time-numerator'] ** 2 + rel['ifp-denominator'] ** 2 + (ksd / k) ** 2),
        'note': 'first-order ratio propagation of the tally standard deviations, '
                'covariances neglected (reported only)'}
    rec['k_minus_1'] = k - 1.0
    a = abs(k - 1.0)
    if arm == 'c1':
        low = ('consistent with the design initial-critical loading (|k - 1| <= 0.02)'
               if label == 'c1' else f'{label}: within the |k - 1| <= 0.02 band')
        rec['reading'] = (low if a <= 0.02 else 'recorded (0.02 < |k - 1| <= 0.05); P1 '
                          'proceeds' if a <= 0.05 else 'STOP for the owner (|k - 1| > 0.05)')
    else:
        rec['reading'] = 'history (c0; the |k - 1| reading applies to c1 only)'
    return rec


def cmd_dt_record(args) -> int:
    B, C, P = _tools()
    out_dir = _fresh_dir(Path(args.out_dir))
    br = Path(args.build_record)
    rec = {'kind': DT_KIND, 'task': TASK, 'phase': PHASE, 'written': now(),
           'build_record': {'path': str(br.resolve()), 'sha256': sha256(br)}}
    corrected = ()
    if args.record:
        crec = json.loads(Path(args.record).read_text())
        corrected = tuple(e['id'] for e in crec['entries'] if e['kind'] == 'cell'
                          and e['action'] in ('changed', 'added'))
        rec['corrections_record'] = {'path': str(Path(args.record).resolve()),
                                     'sha256': sha256(Path(args.record))}
    labels = [l for l in ('c1', 'c0', 'c2') if getattr(args, f'dt1_{l}') or
              getattr(args, f'dt2_{l}')]
    for l in labels:
        _require(getattr(args, f'dt1_{l}') and getattr(args, f'dt2_{l}'),
                 f'deck {l}: both --dt1-{l} and --dt2-{l} are required')
    _require(any(l != 'c0' for l in labels), 'no corrected deck (c1 or c2) given')
    for l in labels:                 # c0 is the power arm (DT1) and history (DT2)
        arm = 'c0' if l == 'c0' else 'c1'
        rec[f'DT1_{l}'] = _dt1(Path(getattr(args, f'dt1_{l}')), C, br, arm,
                               corrected if l != 'c0' else ())
    for l in labels:
        arm = 'c0' if l == 'c0' else 'c1'
        rec[f'DT2_{l}'] = _dt2(Path(getattr(args, f'dt2_{l}')), C, br, arm, l)
    dt2_ok = all(rec[f'DT2_{l}']['returncode'] == 0 and rec[f'DT2_{l}']['lost_particles'] == 0
                 and rec[f'DT2_{l}']['pins']['pass'] for l in labels)
    k_ok = all(abs(rec[f'DT2_{l}']['k_combined'][0] - 1.0) <= 0.05 for l in labels
               if l != 'c0')
    rec['verdicts'] = {'DT1': all(rec[f'DT1_{l}']['pass'] for l in labels),
                       'DT1_power_arm': rec['DT1_c0']['power'] if 'c0' in labels else
                       'not run here (c0 arm of record in p0-r1)',
                       'DT2': bool(dt2_ok and k_ok)}
    for l in labels:
        if l != 'c0':
            rec['verdicts'][f'DT2_reading_{l}'] = rec[f'DT2_{l}']['reading']
    rec['pass'] = bool(rec['verdicts']['DT1'] and rec['verdicts']['DT2'])
    _write_atomic(out_dir / 'dt_record.json', _dumps(rec))
    _write_atomic(out_dir / 'manifest.json', _dumps({
        'kind': DT_KIND + ' manifest', 'dt_record_sha256': sha256(out_dir / 'dt_record.json'),
        'verdicts': rec['verdicts'], 'pass': rec['pass'], 'written': now()}))
    print(json.dumps(rec['verdicts'], indent=1))
    return 0 if rec['pass'] else 1


# ------------------------------------------------------------------ CLI

def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == '--check':
        argv[0] = 'check'
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split('\n\n', 1)[1])
    sub = ap.add_subparsers(dest='mode', required=True)
    g = sub.add_parser('generate', help='c0 -> c1 and the corrections record')
    g.add_argument('--c0', default=str(C0_DEFAULT), help='the pinned deck c0 (default %(default)s)')
    g.add_argument('--variant', choices=VARIANTS + SALT_VARIANTS + (C3_VARIANT,), default='c1',
                   help='c1: CR1-CR7 (TM-728 design salt); c2: CR2-CR7 with c0\'s salt kept at '
                   '922.039 K (owner, 2026-10-13); c2-sc, c2-sp, c2-sa, c2-sb: the P11 salt '
                   'variants of c2 (materials 11 and 32 only; --out and --record-dir fresh '
                   'under 00runs/, never reactors/); c3: the deck of record from P12, the c2-sa '
                   'recipe byte for byte (--out default reactors/MSRE-OpenMC_c3, refused when it '
                   'exists; --record-dir outside reactors/); default %(default)s')
    g.add_argument('--out', help='fresh deck directory (default reactors/MSRE-OpenMC_<variant>; '
                   'c3: a directory that does not exist)')
    g.add_argument('--record-dir', required=True, help='corrections record directory '
                   '(corrections.json, manifest.json)')
    g.add_argument('--rod-tips', nargs=3, type=float, metavar=('Z1', 'Z2', 'Z3'),
                   default=[ROD_TIP_DEFAULT] * 3, help='rod tip z [cm] of rods 1 (+5.08, +5.08), '
                   '2 (-5.08, -5.08), 3 (-5.08, +5.08); default 203.9365 each (card Q17)')
    c = sub.add_parser('check', help='DK1-DK5 (alias --check)')
    c.add_argument('--c0', default=str(C0_DEFAULT), help='the pinned deck c0 (default '
                   '%(default)s)')
    c.add_argument('--c1', '--deck', dest='c1', help='the deck checked (default '
                   'reactors/MSRE-OpenMC_<variant of the record>; a salt variant: required; c3: '
                   'default reactors/MSRE-OpenMC_c3)')
    c.add_argument('--c2', default=str(C2_DEFAULT), help='deck c2, the reference of a salt '
                   'variant\'s SV checks (default %(default)s)')
    c.add_argument('--record', required=True, help='corrections.json of the c1 deck')
    c.add_argument('--check-dir', required=True, help='fresh output directory')
    c.add_argument('--n-points', type=int, default=DK5_N, help='DK5 sample size '
                   '(default %(default)s; smaller samples scale every block)')
    c.add_argument('--seed', type=int, default=DK5_SEED, help='DK5 seed (default %(default)s)')
    c.add_argument('--only', help='comma list of DK2,DK3,DK4,DK5 (DK1 always runs)')
    p = sub.add_parser('dt-prepare', help='DT1/DT2 OpenMC run directory')
    p.add_argument('--deck', required=True)
    p.add_argument('--kind', choices=('debug', 'eigen'), required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--seed', type=int, default=1)
    r = sub.add_parser('dt-debug-run', help='openmc --geometry-debug in a DT1 run directory '
                       '(record first; exit 1 when OpenMC returns nonzero)')
    r.add_argument('--run-dir', required=True)
    r.add_argument('--openmc-binary', required=True, help='OpenMC executable (full path)')
    r.add_argument('--cross-sections', help='cross_sections.xml (default '
                   '$OPENMC_CROSS_SECTIONS)')
    d = sub.add_parser('dt-record', help='DT1/DT2 readings -> dt_record.json')
    for a in ('--dt1-c1', '--dt1-c0', '--dt2-c1', '--dt2-c0', '--dt1-c2', '--dt2-c2'):
        d.add_argument(a, help='run directory (give DT1 and DT2 of each deck run)')
    d.add_argument('--build-record', default=str(BUILD_RECORD))
    d.add_argument('--record', help='corrections.json: report the overlap checks OpenMC made '
                   'in the corrected cells (DT1, reported only)')
    d.add_argument('--out-dir', required=True)
    args = ap.parse_args(argv)
    try:
        return {'generate': cmd_generate, 'check': cmd_check, 'dt-prepare': cmd_dt_prepare,
                'dt-debug-run': cmd_dt_debug_run, 'dt-record': cmd_dt_record}[args.mode](args)
    except Exception as exc:      # noqa: BLE001  (any failure is exit 2)
        print(f'error: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
