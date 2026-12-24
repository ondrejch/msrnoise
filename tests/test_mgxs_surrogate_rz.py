"""TASK-20261201-01 R4b2a: the msre-c3 profile, the raw RZ tallies and the 'rz' sets of
``tools/mgxs_surrogate.py`` (the R4b2 addendum's D1-D8; criteria B2a-1, B2a-2 (on
synthetic replicas), B2a-5, B2a-6 and the tool mutants of B2a-7).

Written from the card (the R4b2a section, the addendum's A1-A11 and D1-D9) and the
committed tool (7f1143d2); the implementer's drivers, evidence and transcript were not
read, only its mutant list. The references are this module's own:

* the card's numbers typed here: D2's 19 r edges, the phi grid (0, 2 pi) with 2 pi =
  ``2.0 * math.pi``, the z grid -89.814 + k 1.984375 (k = 0..192), mesh id 17, the
  c3 pins of A1 (and the in-tree deck's files hashed here), the phases and tasks of D8;
* the profile records of msre-c2 and triga-v0 pinned by the sha256 of their canonical
  JSON as the base tool (master e778d14b) gives them (computed once from its blob);
* openmc.mgxs's formulas for each RZ coefficient written here in numpy (``ref_layout``,
  from the installed package's DiffusionCoefficient, get_condensed_xs, Chi, Beta,
  DecayRate, ReducedAbsorptionXS, ScatterMatrixXS and OpenMC's tally arithmetic:
  a binary operation adds relative errors in quadrature, a sum adds variances), on
  random raw tallies in OpenMC order (energy ascending), every structure, mean and
  standard deviation; D4' on the RZ arrays (analog rate over the TRACKLENGTH flux,
  phi_TL-weighted D) from the raw tallies;
* D5 and D6 on designed arrays, each rule alone at the card's values (0.049, 0.051 of
  the ring maximum and of the replica relative se; exactly 0.05 kept), the
  interpolation over the slice index on Sigma_tr,J by hand, the end rule, the larger
  neighbour se, the ring-wise maximum, the n = 1 rule;
* E4(b), E4(e)'s comparison and the ring sums on designed arrays (exact values);
* a stand-in state point (named classes, no openmc) for ``rz_tally_arrays``: the
  region of a flat mesh bin, and the mesh refusals (a Z-mesh RZ tally, the phi grid
  6.283185, 17 rings);
* ``generate`` with openmc (owl; the CI venv has none, skipped there) on the in-tree c3
  and c2 decks: tallies.xml parsed with ElementTree;
* an end-to-end synthetic msre-c3 export and check (no openmc): the msre-c2 synthetic
  replicas of ``tests/test_mgxs_surrogate_tool.py`` (its truth and plane truth, reused
  by import) with raw Z tallies built from them, their RZ split over 18 rings, and
  the RZ arrays formed by the tool's own functions (wiring only: the arithmetic is
  pinned by ``ref_layout`` above). E4(b) on both quantities, RZ-3 and the labels.

Default suite: everything but the ``generate`` tests (openmc, owl). No ``00runs/``
input. A fix commit after the smoke that touches ``rz_layout_arrays``, ``axial_d``,
``radial_fallback``, ``e4e_*`` or the tally mirror is seen by the sections of the same
names; one in the profile, the mesh or the labels by the constant tests and by
``generate``. Kill map at the end of this module.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from msrnoise import surrogate

import test_mgxs_surrogate_tool as TT
from test_mgxs_surrogate_tool import fake_openmc  # noqa: F401  (fixture)

TM = TT.TM
ROOT = Path(__file__).resolve().parents[1]
C3 = ROOT / 'reactors' / 'MSRE-OpenMC_c3'
C2 = ROOT / 'reactors' / 'MSRE-OpenMC_c2'
HAVE_OPENMC = importlib.util.find_spec('openmc') is not None
needs_openmc = pytest.mark.skipif(not HAVE_OPENMC, reason='openmc is not importable (CI venv)')
pytestmark = pytest.mark.filterwarnings('ignore:Another .* instance already exists with id')

# ---------------------------------------------------------------- card values
# D2 (OQ-19, owner 2026-12-08: 18 rings)
CARD_R = (0.0, 7.0, 14.0, 21.0, 28.0, 35.0, 42.0, 49.0, 56.0, 63.0, 70.168, 70.485, 71.12,
          73.66, 76.2, 102.87, 118.11, 120.65, 156.21)
CARD_PHI = (0.0, 2.0 * math.pi)
CARD_DZ = 1.984375
CARD_Z = tuple(-89.814 + k * CARD_DZ for k in range(193))
NR = 18
RZ_ID = 17
# A1: deck c3 pins
C3_PINS = {'geometry.xml': 'da7856185cd9fed09bae01501087630d6ef19a74f8fed99adfc76a39ec80cefe',
           'materials.xml': '6113a3ca96d0b05136e10607058063f4aa83614bec8048435f61916784207bfa',
           'settings.xml': '46244e33c59b9fb44563726a344a63adcf1b7408cdcca9bd8b67407bd04753d8'}
# D8
CARD_PHASES = ('P2', 'P3a', 'P3b', 'P3', 'P4c1', 'P4c3', 'P6a', 'P6b', 'R4b2a', 'R4b2b')
NEW_TASK, OLD_TASK = 'TASK-20261201-01', 'TASK-20261015-01'
# D1: the base tool's profile records (master e778d14b, tools/mgxs_surrogate.py blob,
# profile_record(name) as json.dumps(sort_keys=True), sha256), computed 2026-12-09
BASE_PROFILE_RECORD_SHA256 = {
    'triga-v0': '8f43e8f94051851cad1806f181da21dab20304abd037051cfe3d0387fb8fdf25',
    'msre-c2': 'faecce2855a50967f71f8cd8cf274e2ea3099fc29b4c8b10178267206ce83f27'}
RZ_EXTRA_RECORD_KEYS = {'rz_mesh', 'rz_approximations', 'rz_rule'}

STRUCTS = ('CASMO-8', 'CASMO-4', 'CASMO-2')
NEST = {'CASMO-8': [[g] for g in range(8)], 'CASMO-4': [[0], [1], [2, 3], [4, 5, 6, 7]],
        'CASMO-2': [[0, 1, 2, 3], [4, 5, 6, 7]]}
NC = 6


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(got, want) -> float:
    g, w = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    assert g.shape == w.shape, (g.shape, w.shape)
    d = float(np.max(np.abs(g - w), initial=0.0))
    s = float(np.max(np.abs(w), initial=0.0))
    return d if s == 0.0 else d / s


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


# ======================================================================= 1. constants (D1, D2, D8)

def test_decks_phases_and_tasks_are_d1_and_d8():
    """DECKS gains 'msre-c3'; PHASES gains 'R4b2a' and 'R4b2b'; a record of
    those two phases names TASK-20261201-01 and every other phase
    TASK-20261015-01 (MI-16)."""
    assert TM.DECKS == ('triga-v0', 'msre-c2', 'msre-c3')
    assert TM.PHASES == CARD_PHASES and TM.TASK == OLD_TASK
    for ph in CARD_PHASES:
        assert TM.task_of(ph) == (NEW_TASK if ph in ('R4b2a', 'R4b2b') else OLD_TASK), ph
    assert TM.LAYOUT_OF == {'Z': 'z', 'XZ': 'xz', 'RZ': 'rz'}
    assert TM.E4E_TOL == 1e-10


def test_known_deck_c3_is_a1_and_the_in_tree_deck():
    """KNOWN_DECKS['MSRE-OpenMC_c3'] holds A1's three sha256, those of the
    in-tree deck; geometry.xml and settings.xml equal c2's pins."""
    assert TM.KNOWN_DECKS['MSRE-OpenMC_c3'] == C3_PINS
    for n, want in C3_PINS.items():
        assert sha256(C3 / n) == want, n
    c2 = TM.KNOWN_DECKS['MSRE-OpenMC_c2']
    assert c2['geometry.xml'] == C3_PINS['geometry.xml']
    assert c2['settings.xml'] == C3_PINS['settings.xml']
    assert c2['materials.xml'] != C3_PINS['materials.xml']


def test_rz_mesh_is_d2():
    """D2: id 17, origin 0, the 19 r edges (18 rings, the ring 63-70.485 cm
    split at 70.168 cm: MB2a-16), phi (0, 2 pi) with 2 pi in double
    (MB2a-10: never 6.283185), z the Z mesh's 193 edges."""
    assert tuple(TM.RZ_R_EDGES) == CARD_R and len(CARD_R) == 19
    assert tuple(TM.RZ_PHI_EDGES) == CARD_PHI
    assert TM.RZ_PHI_EDGES[1] == 6.283185307179586 != 6.283185
    assert tuple(TM.RZ_Z_EDGES) == CARD_Z
    mid, r, phi, z, origin, role = TM.RZ_MESH
    assert (mid, tuple(r), tuple(phi), tuple(z), tuple(origin)) == (
        RZ_ID, CARD_R, CARD_PHI, CARD_Z, (0.0, 0.0, 0.0))
    zm = TM.deck_profile('msre-c3')['meshes']['Z']
    assert CARD_Z[0] == zm[2][2] and CARD_Z[-1] == zm[3][2] == 291.18600000000004
    assert zm[1] == (1, 1, 192) or tuple(zm[1]) == (1, 1, 192)
    assert len(TM.RZ_RING_NAMES) == 18
    assert TM.RZ_RING_NAMES[12].startswith('downcomer') and TM.RZ_RING_NAMES[10].startswith('salt gap')
    assert TM.RZ_NR == 18
    assert isinstance(role, str) and role


# ======================================================================= 2. profiles (D1)

def test_msre_c3_profile_is_c2s_tables_plus_rz():
    """deck_profile('msre-c3') = msre-c2's tables (Z id 11, LZ id 16, entropy
    mesh 15, libraries Z, G0, M, plane moments required, surface 11) with
    deck MSRE-OpenMC_c3, layouts ('Z', 'RZ'), the RZ mesh and the 'rz'
    approximations; msre-c2's and triga-v0's profiles carry no rz key."""
    c2, c3 = TM.deck_profile('msre-c2'), TM.deck_profile('msre-c3')
    assert c3['deck'] == 'MSRE-OpenMC_c3' and c3['name'] == 'msre-c3'
    assert tuple(c3['layouts']) == ('Z', 'RZ') and tuple(c2['layouts']) == ('Z',)
    for k in c2:
        if k not in ('name', 'deck', 'layouts'):
            assert c3[k] == c2[k], k
    assert set(c3) - set(c2) == {'rz_mesh', 'rz_approximations'}
    assert c3['rz_mesh'] == TM.RZ_MESH
    for name in ('msre-c2', 'triga-v0'):
        assert not [k for k in TM.deck_profile(name) if k.startswith('rz')], name
    assert c3['plane_required'] is True and tuple(c3['plane_surfaces']) == (11,)
    assert c3['meshes']['Z'][0] == 11 and c3['plane_mesh'][0] == 16
    assert c3['entropy_mesh'][0] == 15
    assert [x[0] for x in c3['libraries']] == ['Z', 'G0', 'M']


@pytest.mark.parametrize('name', ['triga-v0', 'msre-c2'])
def test_base_profile_records_are_byte_identical(name):
    """D1: profile_record of msre-c2 and triga-v0 stays the base tool's
    (sha256 of its canonical JSON; MB2a-7: no key gained)."""
    r = TM.profile_record(name)
    got = hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()
    assert got == BASE_PROFILE_RECORD_SHA256[name]
    assert not RZ_EXTRA_RECORD_KEYS & set(r)


def test_msre_c3_profile_record():
    """profile_record('msre-c3') = msre-c2's record with name, deck and its
    pins, layouts ['Z', 'RZ'] and the rz block: the cylindrical mesh 17 with
    the D2 grids, dims [18, 1, 192], region order r = iz N_r + ir."""
    c2, c3 = TM.profile_record('msre-c2'), TM.profile_record('msre-c3')
    assert set(c3) == set(c2) | RZ_EXTRA_RECORD_KEYS
    for k in c2:
        if k not in ('name', 'deck', 'deck_files_sha256', 'layouts'):
            assert c3[k] == c2[k], k
    assert c3['deck_files_sha256'] == C3_PINS and c3['layouts'] == ['Z', 'RZ']
    m = c3['rz_mesh']
    assert m['id'] == RZ_ID and m['type'] == 'cylindrical'
    assert m['r_grid'] == list(CARD_R) and m['phi_grid'] == list(CARD_PHI)
    assert m['z_grid'] == list(CARD_Z) and m['origin'] == [0.0, 0.0, 0.0]
    assert m['dims'] == [18, 1, 192] and 'iz * N_r + ir' in m['region_order']
    assert c3['rz_approximations'] == list(TM.MSRE_RZ_APPROXIMATIONS)
    assert 'TASK-20261201-01' in c3['rz_rule']
    assert json.loads(json.dumps(c3)) == c3


def test_msre_rz_approximations_are_d9_iv():
    """D9 (iv): items (1)-(11) with (6s) and (6m); (3), (4), (5), (9), (10)
    are msre-c2's; (2) names the diagonal tensor (radial D4', axial D_J,z);
    (11) the wall."""
    a = TM.MSRE_RZ_APPROXIMATIONS
    assert [x.split()[0] for x in a] == ['(1)', '(2)', '(3)', '(4)', '(5)', '(6s)', '(6m)',
                                         '(7)', '(8)', '(9)', '(10)', '(11)']
    m = TM.MSRE_APPROXIMATIONS
    assert (a[2], a[3], a[4], a[9], a[10]) == (m[2], m[3], m[4], m[9], m[10])
    assert 'axial' in a[1] and 'radial' in a[1] and 'Sigma_tr,J' in a[1]
    assert '156.21' in a[7] and '156.21' in a[11]


def test_deck_files_check_of_the_three_profiles():
    """The deck rule on file hashes (B2a-1, no openmc): msre-c3 takes exactly
    the c3 pins, msre-c2 refuses the c3 deck (materials.xml), the default
    profile refuses the c3 deck naming msre-c3 (it shares three files with c3,
    two with c2) and the c2 deck naming msre-c2."""
    c2 = TM.KNOWN_DECKS['MSRE-OpenMC_c2']
    assert TM.deck_files_check(dict(C3_PINS), 'msre-c3')['deck'] == 'MSRE-OpenMC_c3'
    with pytest.raises(ValueError, match=r"msre-c2: \['materials.xml'\] differ"):
        TM.deck_files_check(dict(C3_PINS), 'msre-c2')
    with pytest.raises(ValueError, match=r"msre-c3: \['materials.xml'\] differ"):
        TM.deck_files_check(dict(c2), 'msre-c3')
    with pytest.raises(ValueError, match='use --deck msre-c3'):
        TM.deck_files_check(dict(C3_PINS), None)
    with pytest.raises(ValueError, match='use --deck msre-c2'):
        TM.deck_files_check(dict(c2), None)
    for n in C3_PINS:
        bad = dict(C3_PINS)
        bad[n] = hashlib.sha256(b'other').hexdigest()
        with pytest.raises(ValueError, match=f"msre-c3: \\['{n}'\\] differ"):
            TM.deck_files_check(bad, 'msre-c3')


# ======================================================================= 3. generate (openmc, owl)

PARAMS = ['--seed', '2790', '--particles', '20000', '--batches', '60', '--inactive', '20']


def _gen(out, deck_dir, *, profile, plane=True, phase='R4b2a'):
    args = ['generate', '--deck-dir', str(deck_dir), '--out-dir', str(out), *PARAMS,
            '--phase', phase]
    if profile is not None:
        args += ['--deck', profile]
    if plane:
        args.append('--plane-moments')
    return TM.main(args)


def _floats(text):
    return [float(x) for x in text.split()]


def _parse(path):
    root = ET.parse(path).getroot()
    meshes = {int(m.get('id')): m for m in root.findall('mesh')}
    filters = {int(f.get('id')): f for f in root.findall('filter')}
    tallies = {int(t.get('id')): t for t in root.findall('tally')}
    return root, meshes, filters, tallies


def _canon(el):
    return ET.canonicalize(ET.tostring(el))


def _tally_sig(t):
    return (t.findtext('scores').split(), t.findtext('nuclides'), t.findtext('estimator'))


@pytest.fixture(scope='module')
def gen_pair(tmp_path_factory):
    """generate msre-c3 on the c3 deck and msre-c2 on the c2 deck, same seed
    and budget (the smoke's: 2790, 2e4 x (20 + 40)), plane moments, phases
    R4b2a and P6a."""
    if not HAVE_OPENMC:
        pytest.skip('openmc is not importable (CI venv)')
    d = tmp_path_factory.mktemp('gen')
    assert _gen(d / 'c3', C3, profile='msre-c3') == 0
    assert _gen(d / 'c2', C2, profile='msre-c2', phase='P6a') == 0
    return d / 'c3', d / 'c2'


@needs_openmc
def test_generate_c3_inputs_and_the_rz_mesh(gen_pair):
    """B2a-1 on a generated c3 run directory: geometry.xml and materials.xml
    are byte copies of the c3 deck; the RZ mesh in tallies.xml has id 17,
    type cylindrical, origin 0 and the r, phi and z grids of D2 exactly
    (parsed doubles equal: MB2a-10, MB2a-16); the spec names the c3 profile,
    task TASK-20261201-01 for phase R4b2a, and carries 'rz'."""
    c3, c2 = gen_pair
    for n in ('geometry.xml', 'materials.xml'):
        assert sha256(c3 / n) == sha256(C3 / n) == C3_PINS[n], n
    _, meshes, _, _ = _parse(c3 / 'tallies.xml')
    m = meshes[RZ_ID]
    assert m.get('type') == 'cylindrical'
    assert _floats(m.findtext('r_grid')) == list(CARD_R)
    assert _floats(m.findtext('phi_grid')) == list(CARD_PHI)
    assert _floats(m.findtext('z_grid')) == list(CARD_Z)
    assert _floats(m.findtext('origin')) == [0.0, 0.0, 0.0]
    spec = json.loads((c3 / 'mgxs_spec.json').read_text())
    assert spec['task'] == NEW_TASK and spec['phase'] == 'R4b2a'
    assert spec['deck_profile'] == TM.profile_record('msre-c3')
    assert spec['rz']['mesh'] == TM.profile_record('msre-c3')['rz_mesh']
    s2 = json.loads((c2 / 'mgxs_spec.json').read_text())
    assert 'rz' not in s2 and s2['task'] == OLD_TASK and s2['deck_profile'] == TM.profile_record(
        'msre-c2')


@needs_openmc
def test_generate_c3_tallies_are_c2s_plus_the_rz_mirror(gen_pair):
    """B2a-1 / D3: the msre-c2 tallies, filters and meshes of the c3
    tallies.xml are element-equal to the msre-c2 directory's (same seed and
    budget); the RZ tallies (ids above every msre-c2 tally) are a one-to-one
    mirror of the Z-library tallies on mesh 11 (the 'current' tally
    excluded) and the plane 'moments' and 'P1 scatter' tallies: same scores,
    nuclides, estimator and non-mesh filters (the same filter ids), the
    first filter a mesh filter on mesh 17 (MB2a-2), the name 'mgxs_surrogate
    RZ ' + the Z tally's."""
    c3, c2 = gen_pair
    _, m3, f3, t3 = _parse(c3 / 'tallies.xml')
    _, m2, f2, t2 = _parse(c2 / 'tallies.xml')
    assert set(m3) == set(m2) | {RZ_ID}
    for i in m2:
        assert _canon(m3[i]) == _canon(m2[i]), i
    for i in f2:
        assert _canon(f3[i]) == _canon(f2[i]), i
    for i in t2:
        assert _canon(t3[i]) == _canon(t2[i]), i
    rz_ids = sorted(set(t3) - set(t2))
    assert rz_ids and min(rz_ids) > max(t2)
    mesh_of = {i: int(f.findtext('bins')) for i, f in f3.items() if f.get('type') == 'mesh'}

    def is_z_source(t):
        fl = [int(x) for x in t.findtext('filters').split()]
        on_z = mesh_of.get(fl[0]) == 11
        name = t.get('name')
        return on_z and name in ('mgxs_surrogate_Z', 'mgxs_surrogate plane moments',
                                 'mgxs_surrogate plane P1 scatter')
    sources = [i for i, t in t2.items() if is_z_source(t)]
    assert len(sources) == len(rz_ids)
    used = set()
    for i in rz_ids:
        t = t3[i]
        fl = [int(x) for x in t.findtext('filters').split()]
        assert mesh_of.get(fl[0]) == RZ_ID, (i, fl)
        assert t.get('name').startswith('mgxs_surrogate RZ ')
        zname = t.get('name')[len('mgxs_surrogate RZ '):]
        hit = [j for j in sources if t2[j].get('name') == zname and _tally_sig(t2[j]) == _tally_sig(t)
               and [int(x) for x in t2[j].findtext('filters').split()][1:] == fl[1:]
               and j not in used]
        assert hit, (i, zname)
        used.add(hit[0])
    assert used == set(sources)
    # the Z library's 'current' tally (a mesh-surface filter) has no mirror
    surf = [i for i, t in t2.items() if f2[int(t.findtext('filters').split()[0])].get('type')
            == 'meshsurface']
    assert surf and not used & set(surf)


@needs_openmc
@pytest.mark.parametrize('case', ['msre-c3 on the c2 deck', 'msre-c2 on the c3 deck',
                                  'default on the c3 deck', 'msre-c3 without plane moments',
                                  'geometry.xml another sha256', 'materials.xml another sha256',
                                  'settings.xml another sha256'])
def test_generate_deck_rule_refusals(tmp_path, capsys, case):
    """B2a-1: each refusal exits 2 with nothing written."""
    import shutil
    out = tmp_path / 'run'
    deck, prof, plane = C3, 'msre-c3', True
    if case == 'msre-c3 on the c2 deck':
        deck = C2
    elif case == 'msre-c2 on the c3 deck':
        prof = 'msre-c2'
    elif case == 'default on the c3 deck':
        prof = None
    elif case == 'msre-c3 without plane moments':
        plane = False
    else:
        deck = tmp_path / 'deck'
        shutil.copytree(C3, deck)
        with open(deck / case.split()[0], 'ab') as f:
            f.write(b'\n')
    assert _gen(out, deck, profile=prof, plane=plane) == 2
    err = capsys.readouterr().err
    assert 'ValueError' in err and not out.exists(), err
    if case == 'default on the c3 deck':
        assert 'use --deck msre-c3' in err


# ======================================================================= 4. raw RZ arithmetic (D4)

def raw_rz(rng, R, *, sizes=None):
    """Random positive raw RZ tallies (role/score -> (mean, std)) in OpenMC
    order (energy ascending), every role of the RZ mirror; chi_in differs
    from the sum of chi_out (MI-5), (n,3n) and (n,4n) are nonzero (MI-1),
    'scatter' P1 differs from 'nu-scatter' P1 (MI-2), the analog flux differs
    from the tracklength flux (MB2a-9)."""
    def pos(*shape, lo=0.5, hi=1.5):
        return lo + (hi - lo) * rng.random(shape)
    G = 8
    flux = pos(R, G, lo=1.0, hi=3.0)
    out = {}

    def put(key, m, f=0.02):
        out[key] = (m, f * m * (0.5 + rng.random(m.shape)))
    put('tl/flux', flux)
    put('tl/total', flux * pos(R, G, lo=0.3, hi=0.6))
    ab = flux * pos(R, G, lo=0.01, hi=0.05)
    put('tl/absorption', ab)
    put('tl/(n,2n)', ab * pos(R, G, lo=0.02, hi=0.05))
    put('tl/(n,3n)', ab * pos(R, G, lo=0.01, hi=0.03))
    put('tl/(n,4n)', ab * pos(R, G, lo=0.005, hi=0.01))
    put('tl/nu-fission', flux * pos(R, G, lo=0.005, hi=0.03))
    put('tl/inverse-velocity', flux * pos(R, G, lo=1e-8, hi=1e-5))
    put('flux_an/flux', flux * pos(R, G, lo=1.01, hi=1.08))
    put('nsc/nu-scatter', flux[:, :, None, None] * pos(R, G, G, 1, lo=0.01, hi=0.1))
    p1n = flux * pos(R, G, lo=0.02, hi=0.05)
    put('p1/nu-scatter', np.stack([flux, p1n], axis=2))
    put('p1/scatter', np.stack([flux * 0.99, p1n * pos(R, G, lo=0.9, hi=0.97)], axis=2))
    cout = pos(R, G, lo=0.0, hi=1.0) * np.array([0.0, 0.0, 0.0, 0.0, 0.01, 0.1, 0.5, 1.0])
    put('chi_out/prompt-nu-fission', cout + 1e-3)
    put('chi_in/prompt-nu-fission', (cout + 1e-3).sum(axis=1, keepdims=True) * pos(R, 1, lo=1.2,
                                                                                  hi=1.4))
    dnf6 = pos(R, NC, lo=1e-4, hi=3e-4)
    put('dg/delayed-nu-fission', dnf6)
    put('dg/decay-rate', dnf6 * np.array([0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01]) * pos(R, NC,
                                                                                       lo=0.98,
                                                                                       hi=1.02))
    put('dnf/delayed-nu-fission', pos(R, NC, G, lo=1e-5, hi=3e-5))
    put('moments/flux', np.stack([flux] + [flux * pos(R, G, lo=-0.3, hi=0.3) for _ in range(8)],
                                 axis=2))
    put('moments/total', np.stack([flux] + [flux * pos(R, G, lo=-0.3, hi=0.3) for _ in range(8)],
                                  axis=2))
    put('p1sc/nu-scatter', flux[:, :, None, None] * pos(R, G, G, 4, lo=0.01, hi=0.1))
    return out


def _asc_to_msr(a, axes):
    a = np.asarray(a, dtype=float)
    for ax in axes:
        a = np.flip(a, axis=ax)
    return np.ascontiguousarray(a)


def _cond(pair, groups, axes):
    m, s = pair
    v = s ** 2
    for ax in axes:
        m = np.stack([sum(np.take(m, g, axis=ax) for g in grp) for grp in groups], axis=ax)
        v = np.stack([sum(np.take(v, g, axis=ax) for g in grp) for grp in groups], axis=ax)
    return m, np.sqrt(v)


def _div(a, b):
    m = a[0] / b[0]
    return m, np.abs(m) * np.sqrt((a[1] / a[0]) ** 2 + (b[1] / b[0]) ** 2)


def _mul(a, b):
    m = a[0] * b[0]
    return m, np.abs(m) * np.sqrt((a[1] / a[0]) ** 2 + (b[1] / b[0]) ** 2)


def _sub(a, b):
    return a[0] - b[0], np.sqrt(a[1] ** 2 + b[1] ** 2)


def ref_layout(raw, s):
    """openmc.mgxs on the raw tallies, written here (msrnoise order)."""
    q = {}
    for k, (m, sd) in raw.items():
        role = k.split('/')[0]
        axes = {'tl': (1,), 'flux_an': (1,), 'chi_out': (1,), 'p1': (1,), 'moments': (1,),
                'nsc': (1, 2), 'p1sc': (1, 2), 'dnf': (2,), 'chi_in': (), 'dg': ()}[role]
        m, sd = _asc_to_msr(m, axes), _asc_to_msr(sd, axes)
        if role == 'nsc':
            m, sd = m[..., 0], sd[..., 0]
        if role == 'chi_in':
            m, sd = m[:, 0], sd[:, 0]
        q[k] = (m, sd)
    fine = s == 'CASMO-8'
    grp = NEST[s]

    def c(k, axes):
        return q[k] if fine else _cond(q[k], grp, axes)
    phi = c('tl/flux', (1,))
    out = {'flux': phi, 'sigma_a_flux': phi, 'nu_sigma_f_flux': phi}
    out['sigma_t'] = _div(c('tl/total', (1,)), phi)
    a2, a3, a4 = c('tl/(n,2n)', (1,)), c('tl/(n,3n)', (1,)), c('tl/(n,4n)', (1,))
    ab = c('tl/absorption', (1,))
    red = (ab[0] - a2[0] - 2.0 * a3[0] - 3.0 * a4[0],
           np.sqrt(ab[1] ** 2 + a2[1] ** 2 + (2.0 * a3[1]) ** 2 + (3.0 * a4[1]) ** 2))
    out['sigma_a'] = _div(red, phi)
    nuf = c('tl/nu-fission', (1,))
    out['nu_sigma_f'] = _div(nuf, phi)
    iv = _div(c('tl/inverse-velocity', (1,)), phi)
    out['inverse_velocity'] = iv
    out['v'] = (1.0 / iv[0], iv[1] / iv[0] ** 2)
    cin = q['chi_in/prompt-nu-fission']
    out['chi_prompt'] = _div(c('chi_out/prompt-nu-fission', (1,)), (cin[0][:, None], cin[1][:, None]))
    fan = c('flux_an/flux', (1,))
    out['scatter_flux'] = fan
    nsc = c('nsc/nu-scatter', (1, 2))                      # [r, from, to]
    sc = _div(nsc, (fan[0][:, :, None], fan[1][:, :, None]))
    out['scatter'] = (np.swapaxes(sc[0], 1, 2), np.swapaxes(sc[1], 1, 2))
    dnf = c('dnf/delayed-nu-fission', (2,))
    out['beta_region'] = _div(dnf, (nuf[0][:, None, :], nuf[1][:, None, :]))
    out['lambda_region'] = _div(q['dg/decay-rate'], q['dg/delayed-nu-fission'])
    out['nu_fission_rate'] = nuf
    out['fission_production'] = (nuf[0].sum(axis=1), np.sqrt((nuf[1] ** 2).sum(axis=1)))
    for name, score in (('D', 'nu-scatter'), ('D_variant', 'scatter')):
        p1 = q[f'p1/{score}']
        p1 = (p1[0][:, :, 1], p1[1][:, :, 1])
        tr = _sub(_div(q['tl/total'], q['tl/flux']), _div(p1, q['flux_an/flux']))
        d8 = (1.0 / tr[0] / 3.0, tr[1] / tr[0] ** 2 / 3.0)
        if fine:
            out[name] = d8
        else:
            num = _cond(_mul(d8, q['tl/flux']), grp, (1,))
            out[name] = _div(num, phi)
    res = {}
    for k, (m, sd) in out.items():
        res[k], res[k + '_std'] = m, sd
    res['chi_denominator'] = cin[0]
    if fine:
        res['nu_scatter_rate'] = np.swapaxes(nsc[0], 1, 2)
        res['nu_scatter_rate_std'] = np.swapaxes(nsc[1], 1, 2)
        for name, score in (('p1_nu_scatter_rate', 'nu-scatter'), ('p1_scatter_rate', 'scatter')):
            p1 = q[f'p1/{score}']
            res[name], res[name + '_std'] = p1[0][:, :, 1], p1[1][:, :, 1]
    return res


@pytest.fixture(scope='module')
def raw6():
    return raw_rz(np.random.default_rng(20261209), 6)


@pytest.mark.parametrize('s', STRUCTS)
def test_rz_layout_arrays_are_openmc_mgxs_formulas(raw6, s):
    """D4: rz_layout_arrays gives exactly the keys of layout_arrays (and, for
    CASMO-8, d4_raw_arrays) with every coefficient equal to openmc.mgxs's
    formula and condensation written here, means and standard deviations,
    within 1e-13 relative (the reduced absorption with 2 (n,3n) and 3 (n,4n):
    MI-1; D from the 'nu-scatter' P1 and D_variant from 'scatter': MI-2; the
    coarse D the phi_TL-weighted fine D: MI-3; scatter [to, from]: MI-4; chi
    over chi_in: MI-5; the quadrature of a ratio's errors: MI-6)."""
    got = TM.rz_layout_arrays(raw6, s)
    want = ref_layout(raw6, s)
    assert set(got) == set(want), sorted(set(got) ^ set(want))
    for k in sorted(want):
        g, w = np.asarray(got[k]), np.asarray(want[k])
        assert g.shape == w.shape, k
        assert rel(g, w) <= 1e-13, (k, rel(g, w))


def test_rz_layout_arrays_keys_cover_the_z_library():
    """The keys E4(e) compares are layout_arrays' (the Z replica names) and
    the D4' rates of d4_raw_arrays."""
    assert set(TM.RZ_LAYOUT_KEYS) == {
        'D', 'D_variant', 'sigma_a', 'sigma_t', 'nu_sigma_f', 'inverse_velocity', 'chi_prompt',
        'flux', 'sigma_a_flux', 'nu_sigma_f_flux', 'scatter_flux', 'scatter', 'beta_region',
        'lambda_region', 'nu_fission_rate', 'chi_denominator', 'fission_production', 'v'}
    assert set(TM.RZ_D4_KEYS) == {'nu_scatter_rate', 'p1_nu_scatter_rate', 'p1_scatter_rate'}


def d4_reference(raw, s):
    """D4' (card P3a) on the raw tallies: scatter[to, from] = R_an[to, from] /
    phi_TL[from], D = 1 / (3 (sigma_t - P1 / phi_TL)); condensed: R_an and
    phi_TL summed before the division, D the phi_TL-weighted fine D."""
    phi = _asc_to_msr(raw['tl/flux'][0], (1,))
    tot = _asc_to_msr(raw['tl/total'][0], (1,))
    nsc = _asc_to_msr(raw['nsc/nu-scatter'][0], (1, 2))[..., 0]          # [r, from, to]
    p1 = _asc_to_msr(raw['p1/nu-scatter'][0], (1,))[:, :, 1]
    D8 = 1.0 / (3.0 * (tot / phi - p1 / phi))
    if s == 'CASMO-8':
        return np.swapaxes(nsc / phi[:, :, None], 1, 2), D8
    grp = NEST[s]
    R = phi.shape[0]
    pc = np.stack([phi[:, g].sum(axis=1) for g in grp], axis=1)
    Rc = np.zeros((R, len(grp), len(grp)))
    for a, ga in enumerate(grp):
        for b, gb in enumerate(grp):
            Rc[:, a, b] = nsc[:, ga][:, :, gb].sum(axis=(1, 2))        # [from a, to b]
    sc = np.swapaxes(Rc / pc[:, :, None], 1, 2)
    Dc = np.stack([(D8[:, g] * phi[:, g]).sum(axis=1) for g in grp], axis=1) / pc
    return sc, Dc


def test_rz_d4_prime_uses_the_tracklength_flux(raw6):
    """MB2a-9: the RZ replica arrays after apply_d4_prime('RZ') hold D4'
    (the analog rate over the tracklength flux) for scatter and D in every
    structure, and the openmc.mgxs forms (analog flux) under *_openmc_mgxs;
    the two differ by the analog/tracklength ratio (1-8 %)."""
    arrs = {}
    for s in STRUCTS:
        arrs.update({f'RZ/{s}/{k}': v for k, v in TM.rz_layout_arrays(raw6, s).items()})
    TM.apply_d4_prime(arrs, 'RZ')
    for s in STRUCTS:
        sc, D = d4_reference(raw6, s)
        assert rel(arrs[f'RZ/{s}/scatter'], sc) <= 1e-13, s
        assert rel(arrs[f'RZ/{s}/D'], D) <= 1e-13, s
        assert rel(arrs[f'RZ/{s}/scatter_openmc_mgxs'], sc) > 5e-3
        want_mg = ref_layout(raw6, s)
        assert rel(arrs[f'RZ/{s}/D_openmc_mgxs'], want_mg['D']) <= 1e-13


def test_ring_sum_and_rz_raw_ring_sums():
    """ring_sum over regions r = iz nr + ir (MB2a-1: never iz + N_z ir): the
    sum over the rings of each slice, the std in quadrature (MI-7), exact on
    integers; rz_raw(nr=) sums means plainly and stds in quadrature."""
    nz, nr = 4, 3
    a = np.array([[100.0 * (r // nr) + (r % nr) + 1, 2.0 * r + 1] for r in range(nz * nr)])
    s = TM.ring_sum(a, nr)
    q = TM.ring_sum(a, nr, quadrature=True)
    for iz in range(nz):
        rows = [iz * nr + ir for ir in range(nr)]
        assert np.array_equal(s[iz], a[rows].sum(axis=0))
        assert np.array_equal(q[iz], np.sqrt((a[rows] ** 2).sum(axis=0)))
    assert s.shape == (nz, 2)
    with pytest.raises(ValueError, match='not N_z x'):
        TM.ring_sum(np.ones((10, 2)), 3)
    rep = {}
    rng = np.random.default_rng(5)
    raw = raw_rz(rng, nz * nr)
    for k, (m, sd) in raw.items():
        rep[f'RZT/{k}'], rep[f'RZT/{k}_std'] = m, sd
    rs = TM.rz_raw(rep, nr=nr)
    for k, (m, sd) in raw.items():
        mm = m.reshape((nz, nr) + m.shape[1:])
        ss = sd.reshape((nz, nr) + sd.shape[1:])
        assert rel(rs[k][0], mm.sum(axis=1)) <= 1e-15, k
        assert rel(rs[k][1], np.sqrt((ss ** 2).sum(axis=1))) <= 1e-15, k


def test_e4b_rz_sums_over_the_rings():
    """E4(b) (D7): the RZ values summed over the rings against the Z slices,
    per group relative to max|Z| of the group, the largest over groups: 0 for
    the exact sums; a perturbation d of one entry gives |d| / max|Z_g|
    (MB2a-5: summing over z is refused or wrong)."""
    nz, nr = 5, 3
    rng = np.random.default_rng(11)
    rz = 1.0 + rng.random((nz * nr, 2))
    rz[:, 1] *= 100.0
    z = rz.reshape(nz, nr, 2).sum(axis=1)
    assert TM.e4b_rz(z, rz, nr) <= 1e-15
    bad = rz.copy()
    bad[7, 0] += 1e-6                                  # slice 2, ring 1, group 0
    want = 1e-6 / np.abs(z[:, 0]).max()
    assert TM.e4b_rz(z, bad, nr) == pytest.approx(want, rel=1e-6)


def test_e4e_compare_uses_the_abs_max_denominator():
    """E4(e)'s comparison (D7): max|got - want| / max|want| over the finite
    entries (MB2a-11: a signed max(want) would read 0.25 here, not 0.05);
    non-finite entries must sit at the same places with the same values."""
    r = TM.e4e_compare([-10.0, 1.5, 2.0], [-10.0, 1.0, 2.0])
    assert r['rel'] == 0.05 and r['nonfinite_equal'] is True and r['n_nonfinite'] == 0
    r = TM.e4e_compare([np.inf, 1.0], [np.inf, 1.0])
    assert r['rel'] == 0.0 and r['nonfinite_equal'] is True and r['n_nonfinite'] == 1
    r = TM.e4e_compare([1.0, 1.0], [np.inf, 1.0])
    assert r['rel'] == math.inf and r['nonfinite_equal'] is False
    with pytest.raises(ValueError, match='shapes differ'):
        TM.e4e_compare([1.0], [1.0, 2.0])


# ======================================================================= 5. D5 and D6 rules

def test_radial_fallback_d5():
    """D5 (OQ-21): D = 1/(3 sigma_t), D_std = D sigma_t_std / sigma_t and
    D_fallback where D4' is not finite, zero or negative, or (n >= 2) its
    replica relative se exceeds 0.05: 0.051 falls back (MB2a-6), 0.049 and
    exactly 0.05 keep D4' (MI-11)."""
    D = np.array([[np.nan, 0.0], [-0.2, 1.0], [1.0, 1.0], [1.25, 1.0]])
    st = np.array([[0.5, 0.6], [0.7, 0.8], [0.9, 1.1], [1.2, 1.3]])
    sts = 0.01 * st
    Ds = 0.003 * np.ones_like(D)
    a, b = np.ones_like(D), np.ones_like(D)
    a[2, 0], b[2, 0] = 1.051, 0.949               # rse 0.051 (pooled D = 1)
    a[2, 1], b[2, 1] = 1.049, 0.951               # rse 0.049
    a[3, 0], b[3, 0] = 1.0625, 0.9375             # rse 0.0625 / 1.25 = 0.05 exactly
    with np.errstate(invalid='ignore', divide='ignore'):     # D's NaN and 0 entries
        rse = TM.replica_se([a, b]) / np.abs(D)
    assert rse[3, 0] == 0.05 and 0.0509 < rse[2, 0] < 0.0511 and 0.0489 < rse[2, 1] < 0.0491
    Dr, Drs, fb = TM.radial_fallback(D, Ds, [a, b], st, sts)
    want_fb = np.array([[True, True], [True, False], [True, False], [False, False]])
    assert np.array_equal(fb, want_fb)
    assert np.array_equal(Dr[fb], (1.0 / (3.0 * st))[fb])
    assert np.array_equal(Drs[fb], ((1.0 / (3.0 * st)) * sts / st)[fb])
    assert np.array_equal(Dr[~fb], D[~fb]) and np.array_equal(Drs[~fb], Ds[~fb])


def test_radial_fallback_one_replica_applies_only_the_first_rule():
    """n = 1: only 'not finite and > 0' applies (no replica se)."""
    D = np.array([[1.0, -1.0], [2.0, np.inf]])
    st = np.full((2, 2), 0.5)
    Dr, _, fb = TM.radial_fallback(D, 0.5 * np.abs(np.nan_to_num(D, posinf=1)), [D], st, 0.01 * st)
    assert np.array_equal(fb, [[False, True], [False, True]])
    assert Dr[0, 0] == 1.0 and Dr[1, 0] == 2.0 and Dr[0, 1] == 1.0 / 1.5


def _moments(nk, nr, G, J, tr, S1=0.3):
    """One replica's (R_kept, G) moments with Sigma_tr,J = tr: T = tr J + S1."""
    J = np.asarray(J, dtype=float).reshape(nk * nr, G)
    tr = np.asarray(tr, dtype=float).reshape(nk * nr, G)
    S = np.full_like(J, S1)
    T = tr * J + S
    return {'J': J, 'T': T, 'S1': S, 'J_std': 0.01 * np.abs(J), 'T_std': 0.01 * np.abs(T),
            'S1_std': 0.01 * S}


def _base_field(nk=6, nr=2, G=2):
    """J positive and well resolved; Sigma_tr,J varying by slice (factor 2
    between neighbours somewhere, so linear in Sigma_tr,J and in D differ)."""
    k = np.arange(nk)[:, None, None]
    ir = np.arange(nr)[None, :, None]
    g = np.arange(G)[None, None, :]
    J = (1.0 + 0.1 * k) * (1.0 - 0.2 * ir) * (1.0 + 0.05 * g) * np.ones((nk, nr, G))
    tr = (0.2 + 0.1 * k + 0.01 * ir + 0.001 * g) * np.ones((nk, nr, G))
    return J, tr


def _axial(per, nk=6, nr=2, G=2):
    st = np.full((nk * nr, G), 0.4)
    return TM.axial_d(per, st, 0.01 * st, nr)


def _cell(k, ir, nr=2):
    return k * nr + ir


def test_axial_d_resolved_cells_take_d_j():
    J, tr = _base_field()
    per = [_moments(6, 2, 2, J, tr), _moments(6, 2, 2, J, tr)]
    ax = _axial(per)
    assert not ax['unresolved'].any()
    assert rel(ax['D_z'], 1.0 / (3.0 * tr.reshape(12, 2))) <= 1e-14
    assert np.array_equal(ax['D_z'], ax['D_J'])


def test_axial_d_sigma_tr_rule_and_interpolation_on_sigma_tr():
    """D6: Sigma_tr,J <= 0 alone sets the cell unresolved and D_z_interp;
    D_z = 1/(3 Sigma_tr,interp), Sigma_tr linear over the slice index from
    the resolved neighbours (to 1e-15 relative; MB2a-14: never D_J
    interpolated), D_z_std = D_z x the larger neighbour relative se (MI-9)."""
    J, tr = _base_field()
    tr[2, 0, 0] = -0.1
    tr[3, 0, 0] = -0.2
    tr[1, 0, 0], tr[4, 0, 0] = 0.2, 0.8                      # factor 4 between neighbours
    tr_a, tr_b = tr.copy(), tr.copy()
    tr_a[1, 0, 0], tr_b[1, 0, 0] = 0.2 * 1.01, 0.2 * 0.99    # small spread at slice 1
    tr_a[4, 0, 0], tr_b[4, 0, 0] = 0.8 * 1.03, 0.8 * 0.97    # larger spread at slice 4
    per = [_moments(6, 2, 2, J, tr_a), _moments(6, 2, 2, J, tr_b)]
    ax = _axial(per)
    un = ax['unresolved'].reshape(6, 2, 2)
    assert un[2, 0, 0] and un[3, 0, 0] and un.sum() == 2
    assert ax['unresolved_sigma_tr'].reshape(6, 2, 2)[2, 0, 0]
    assert not ax['unresolved_J'].any() and not ax['unresolved_se'].any()
    interp = ax['D_z_interp'].reshape(6, 2, 2)
    assert interp[2, 0, 0] and interp[3, 0, 0] and not ax['D_z_fallback'].any()
    tr_pool = ax['Sigma_tr_J'].reshape(6, 2, 2)[:, 0, 0]
    a, b = tr_pool[1], tr_pool[4]
    for k, f in ((2, 1.0 / 3.0), (3, 2.0 / 3.0)):
        want = 1.0 / (3.0 * (a + (b - a) * f))
        got = ax['D_z'][_cell(k, 0), 0]
        assert abs(got - want) <= 1e-15 * want, (k, got, want)
        d_lin = ax['D_J'][_cell(1, 0), 0] + (ax['D_J'][_cell(4, 0), 0] - ax['D_J'][_cell(1, 0), 0]) * f
        assert abs(d_lin - want) > 1e-2 * want                   # the D-linear mutant differs
    rse = ax['D_J_std'] / np.abs(ax['D_J'])
    r1, r4 = rse[_cell(1, 0), 0], rse[_cell(4, 0), 0]
    assert r4 > 2 * r1
    for k in (2, 3):
        c = _cell(k, 0)
        assert ax['D_z_std'][c, 0] == ax['D_z'][c, 0] * r4


def test_axial_d_end_rule_takes_the_nearest_resolved_value():
    """MI-8: an unresolved first or last slice takes the nearest resolved
    Sigma_tr,J (numpy.interp), never a linear extrapolation."""
    J, tr = _base_field()
    tr[0, 1, 1] = -0.5
    tr[5, 1, 1] = -0.5
    per = [_moments(6, 2, 2, J, tr)] * 2
    ax = _axial(per)
    trp = ax['Sigma_tr_J'].reshape(6, 2, 2)[:, 1, 1]
    for k, near in ((0, 1), (5, 4)):
        c = _cell(k, 1)
        assert ax['D_z_interp'][c, 1]
        assert ax['D_z'][c, 1] == 1.0 / (3.0 * trp[near])
    assert abs(trp[1] - trp[2]) > 0.05                              # extrapolation would differ


@pytest.mark.parametrize('frac,unresolved', [(0.049, True), (0.051, False), (0.05, False)])
def test_axial_d_j_rule_against_the_ring_maximum(frac, unresolved):
    """|J_z| < 0.05 max over the kept slices of |J_z| of the same ring and
    group: 0.049 unresolved, 0.051 resolved, exactly 0.05 x max (the same
    double on both sides of the strict test) resolved (OM-2)."""
    J, tr = _base_field()
    J[3, 1, 0] = frac * J[:, 1, 0].max()
    per = [_moments(6, 2, 2, J, tr)] * 2
    ax = _axial(per)
    c = _cell(3, 1)
    assert ax['unresolved_J'][c, 0] == unresolved
    assert ax['unresolved'].sum() == int(unresolved)
    assert ax['J_z_ring_max'][1, 0] == J[:, 1, 0].max()


def test_axial_d_j_rule_is_ring_wise_not_group_wide():
    """MB2a-13: an outer ring whose |J_z| is 1 % of the core ring's stays
    resolved (its own maximum is the reference); the ring maxima per (ring,
    group) are recorded."""
    J, tr = _base_field()
    J[:, 1, :] *= 0.01
    per = [_moments(6, 2, 2, J, tr)] * 2
    ax = _axial(per)
    assert not ax['unresolved'].any()
    assert np.array_equal(ax['J_z_ring_max'], np.abs(J).max(axis=0))


@pytest.mark.parametrize('target,unresolved', [(0.051, True), (0.049, False)])
def test_axial_d_se_rule(target, unresolved):
    """n >= 2: the replica relative se of D_J above 0.05 sets the cell
    unresolved (0.051), 0.049 not (two replicas Sigma_tr t(1 +- e), rse =
    e / (1 - e^2))."""
    e = (-1.0 + math.sqrt(1.0 + 4.0 * target ** 2)) / (2.0 * target)
    J, tr = _base_field()
    ta, tb = tr.copy(), tr.copy()
    ta[2, 0, 1] *= 1.0 + e
    tb[2, 0, 1] *= 1.0 - e
    ax = _axial([_moments(6, 2, 2, J, ta), _moments(6, 2, 2, J, tb)])
    c = _cell(2, 0)
    rse = ax['D_J_std'][c, 1] / abs(ax['D_J'][c, 1])
    assert abs(rse - target) < 1e-4
    assert ax['unresolved_se'][c, 1] == unresolved
    assert ax['unresolved'].sum() == int(unresolved)


def test_axial_d_one_replica_has_no_se_rule():
    """MI-10: n = 1 applies no se test (D_J_std NaN); resolved cells keep
    D_J with the batch standard deviation by tally arithmetic."""
    J, tr = _base_field()
    p = _moments(6, 2, 2, J, tr)
    ax = _axial([p])
    assert not ax['unresolved'].any() and not ax['unresolved_se'].any()
    assert np.all(np.isnan(ax['D_J_std']))
    num = p['T'] - p['S1']
    relb = np.sqrt((p['T_std'] ** 2 + p['S1_std'] ** 2) / num ** 2 + p['J_std'] ** 2 / p['J'] ** 2)
    assert rel(ax['D_z_std'], np.abs(ax['D_J']) * relb) <= 1e-14
    assert np.array_equal(ax['D_z'], ax['D_J'])


def test_axial_d_ring_without_a_resolved_slice_falls_back():
    """A ring and group with no resolved slice: D_z = 1/(3 sigma_t), D_z_std
    by D5's rule, D_z_fallback."""
    J, tr = _base_field()
    tr[:, 1, 0] = -0.3
    per = [_moments(6, 2, 2, J, tr)] * 2
    nk, nr, G = 6, 2, 2
    st = 0.3 + 0.01 * np.arange(nk * nr * G).reshape(nk * nr, G)
    sts = 0.02 * st
    ax = TM.axial_d(per, st, sts, nr)
    fb = ax['D_z_fallback'].reshape(nk, nr, G)
    assert fb[:, 1, 0].all() and fb.sum() == nk
    assert not ax['D_z_interp'].any()
    cells = [_cell(k, 1) for k in range(nk)]
    assert np.array_equal(ax['D_z'][cells, 0], 1.0 / (3.0 * st[cells, 0]))
    assert np.array_equal(ax['D_z_std'][cells, 0], (1.0 / (3.0 * st[cells, 0])) * sts[cells, 0]
                          / st[cells, 0])


def test_rz_kept_and_rz3():
    """D5: the kept RZ regions are every ring of the kept Z slices k0..k1
    (MI-17); RZ-3 refuses a kept cell without positive tracklength flux in
    one CASMO-8 group, naming ring, slice, group and seed (MI-12: the
    CASMO-2 sums are positive there), and ignores cells outside the kept
    range."""
    kept = TM.rz_kept(21, 57)
    assert np.array_equal(kept, np.arange(21 * 18, 58 * 18))
    assert np.array_equal(TM.rz_kept(0, 0), np.arange(18))
    R = 80 * 18
    phi8 = np.ones((R, 8))
    rep = {'RZ/CASMO-8/flux': phi8, 'RZ/CASMO-2/flux': np.full((R, 2), 4.0),
           'RZ/CASMO-4/flux': np.ones((R, 4))}
    TM.rz3_check([rep, rep], [2790, 2791], kept)
    bad = {k: v.copy() for k, v in rep.items()}
    bad['RZ/CASMO-8/flux'][20 * 18 + 3, 6] = 0.0          # outside the kept range
    TM.rz3_check([rep, bad], [2790, 2791], kept)
    bad['RZ/CASMO-8/flux'][30 * 18 + 5, 6] = 0.0          # ring 5, slice 30
    with pytest.raises(ValueError, match=r'RZ-3: kept RZ cell ring 5, slice 30 \(region 545\) '
                                         r'has no positive tracklength flux in CASMO-8 group 6 '
                                         r'\(seed 2791'):
        TM.rz3_check([rep, bad], [2790, 2791], kept)


# ======================================================================= 6. state-point reader

class MeshFilter:
    def __init__(self, mesh):
        self.mesh, self.num_bins = mesh, None


def _named(name):
    return type(name, (), {'__init__': lambda self, n: setattr(self, 'num_bins', n)})


EnergyFilter, EnergyoutFilter = _named('EnergyFilter'), _named('EnergyoutFilter')
LegendreFilter, DelayedGroupFilter = _named('LegendreFilter'), _named('DelayedGroupFilter')
SphericalHarmonicsFilter = _named('SphericalHarmonicsFilter')
FILTERS = {'EnergyFilter': EnergyFilter, 'EnergyoutFilter': EnergyoutFilter,
           'LegendreFilter': LegendreFilter, 'DelayedGroupFilter': DelayedGroupFilter,
           'SphericalHarmonicsFilter': SphericalHarmonicsFilter}


class CylindricalMesh:
    def __init__(self, r=CARD_R, phi=CARD_PHI, z=CARD_Z, mid=RZ_ID, origin=(0.0, 0.0, 0.0)):
        self.id, self.r_grid, self.phi_grid, self.z_grid = mid, np.array(r), np.array(phi), np.array(z)
        self.origin = np.array(origin, dtype=float)


class RegularMesh:
    def __init__(self, want):
        self.id, self.dimension, self.lower_left, self.upper_right = (
            want[0], list(want[1]), list(want[2]), list(want[3]))


class FakeTally:
    def __init__(self, mesh, role, n_regions, coder):
        scores, est, rest = TM.RZ_ROLES[role]
        self.scores, self.estimator = list(scores), est
        self.filters = [MeshFilter(mesh)] + [FILTERS[k](n) for k, n in rest]
        nb = n_regions * int(np.prod([n for _, n in rest]))
        mean = np.empty((nb, 1, len(scores)))
        for i in range(len(scores)):
            mean[:, 0, i] = coder(np.arange(nb), i)
        self.mean, self.std_dev = mean, 0.01 * np.abs(mean) + 1e-9


def fake_sp(rz_mesh=None, z_for_rz=False):
    pr = TM.deck_profile('msre-c3')
    zmesh = RegularMesh(pr['meshes']['Z'])
    rz = rz_mesh or CylindricalMesh()
    tallies, spec = {}, {'rz': {'tallies': {}}}
    for i, role in enumerate(TM.RZ_ROLE_ORDER):
        rest = int(np.prod([n for _, n in TM.RZ_ROLES[role][2]]))

        def coder(b, s, rest=rest):          # region = flat bin // rest; encode it
            reg = b // rest
            return 1e4 * (reg // 18) + 10.0 * (reg % 18) + (b % rest) * 1e-3 + s * 1e-1 + 1.0
        tallies[100 + i] = FakeTally(zmesh if z_for_rz else rz, role, 3456, coder)
        tallies[200 + i] = FakeTally(zmesh, role, 192, lambda b, s: 1.0 + b + s)
        spec['rz']['tallies'][role] = {'rz_id': 100 + i, 'z_id': 200 + i}
    return types.SimpleNamespace(tallies=tallies), spec, pr


def test_rz_tally_arrays_region_is_the_flat_mesh_bin():
    """The raw RZ arrays put region r = iz 18 + ir first (the flat mesh bin,
    r fastest), the non-mesh filters after it in OpenMC order, with _std (the
    tally's std_dev); the Z means beside them (192 slices first)."""
    sp, spec, pr = fake_sp()
    out = TM.rz_tally_arrays(sp, spec, pr)
    for role in TM.RZ_ROLE_ORDER:
        rest = tuple(n for _, n in TM.RZ_ROLES[role][2])
        for i, score in enumerate(TM.RZ_ROLES[role][0]):
            a = out[f'RZT/{role}/{score}']
            assert a.shape == (3456,) + rest and out[f'RZT/{role}/{score}_std'].shape == a.shape
            # the std is the tally's std_dev (FakeTally: 0.01 |mean| + 1e-9), never the mean (OM-1)
            assert np.array_equal(out[f'RZT/{role}/{score}_std'], 0.01 * np.abs(a) + 1e-9), role
            assert out[f'ZT/{role}/{score}'].shape == (192,) + rest
            for r in (0, 17, 18, 3455, 21 * 18 + 12):
                first = a[r].reshape(-1)[0]
                assert first == 1e4 * (r // 18) + 10.0 * (r % 18) + i * 1e-1 + 1.0, (role, r)
            assert f'ZT/{role}/{score}_std' not in out


@pytest.mark.parametrize('case', ['Z mesh for an RZ tally', 'phi 6.283185', '17 rings',
                                  'mesh id 18', 'z grid shifted', 'origin off the axis'])
def test_rz_tally_arrays_refuses_another_mesh(case):
    """MI-13 / MB2a-2: an RZ tally on the Z mesh is refused; so is an RZ mesh
    whose phi grid is (0, 6.283185) (MB2a-10), with 17 rings (70.168 dropped,
    MB2a-16), another id, another z grid, or an origin off the axis (D2:
    origin (0, 0, 0); OM-9)."""
    if case == 'Z mesh for an RZ tally':
        sp, spec, pr = fake_sp(z_for_rz=True)
    else:
        r, phi, z, mid, origin = CARD_R, CARD_PHI, CARD_Z, RZ_ID, (0.0, 0.0, 0.0)
        if case == 'phi 6.283185':
            phi = (0.0, 6.283185)
        elif case == '17 rings':
            r = tuple(x for x in CARD_R if x != 70.168)
        elif case == 'mesh id 18':
            mid = 18
        elif case == 'origin off the axis':
            origin = (0.0, 0.0, 1.0e-3)
        else:
            z = tuple(x + 1e-9 for x in CARD_Z)
        sp, spec, pr = fake_sp(rz_mesh=CylindricalMesh(r, phi, z, mid, origin))
    with pytest.raises(ValueError):
        TM.rz_tally_arrays(sp, spec, pr)


def test_rz_plane_fine_from_raw_moments():
    """The RZ plane moments of one replica: J the flux moment's Omega_z bin
    (2), T the total moment's bin 2, S1 the P1 scatter bin 2 summed over
    every incoming group (from the [from, to] raw tally), msrnoise order;
    stds of J, T, S1 (S1 in quadrature)."""
    rng = np.random.default_rng(3)
    raw = raw_rz(rng, 4)
    rep = {}
    for k, (m, sd) in raw.items():
        rep[f'RZT/{k}'], rep[f'RZT/{k}_std'] = m, sd
    f = TM.rz_plane_fine(rep)
    mf = _asc_to_msr(raw['moments/flux'][0], (1,))
    mt = _asc_to_msr(raw['moments/total'][0], (1,))
    p1 = _asc_to_msr(raw['p1sc/nu-scatter'][0], (1, 2))           # [r, from, to, bin]
    p1s = _asc_to_msr(raw['p1sc/nu-scatter'][1], (1, 2))
    assert np.array_equal(f['J'], mf[:, :, 2]) and np.array_equal(f['T'], mt[:, :, 2])
    assert np.array_equal(f['M00'], mf[:, :, 0]) and np.array_equal(f['M20'], mf[:, :, 6])
    S1 = np.array([[p1[r, :, g, 2].sum() for g in range(8)] for r in range(4)])
    S1s = np.array([[math.sqrt((p1s[r, :, g, 2] ** 2).sum()) for g in range(8)] for r in range(4)])
    assert rel(f['S1'], S1) <= 1e-15 and rel(f['S1_std'], S1s) <= 1e-15


# ======================================================================= 7. end to end (synthetic)

C3_ROLES_IDS = {role: {'rz_id': 40 + i, 'z_id': 1 + i} for i, role in enumerate(
    ('tl', 'flux_an', 'nsc', 'p1', 'chi_in', 'chi_out', 'dg', 'dnf', 'moments', 'p1sc'))}


def _msr_to_asc(a, axes):
    return _asc_to_msr(a, axes)


def _zt_from_truth(rep):
    """Raw Z tallies (OpenMC order) whose openmc.mgxs arrays are a synthetic
    replica's own (its CASMO-8 Z arrays and plane moments)."""
    p = 'Z/CASMO-8/'
    phi, phs = rep[p + 'flux'], rep[p + 'flux_std']
    one = lambda m: (m, 0.01 * np.abs(m) + 1e-300)          # noqa: E731
    sa = rep[p + 'sigma_a'] * phi
    n2, n3, n4 = 0.01 * sa, 0.003 * sa, 0.001 * sa
    nsr = rep[p + 'nu_scatter_rate']                         # [r, to, from]
    nuf = rep[p + 'nu_fission_rate']
    dnf = rep[p + 'beta_region'] * nuf[:, None, :]
    den = rep[p + 'chi_denominator']
    out = {
        'tl/flux': (phi, phs), 'tl/total': one(rep[p + 'sigma_t'] * phi),
        'tl/absorption': one(sa + n2 + 2.0 * n3 + 3.0 * n4), 'tl/(n,2n)': one(n2),
        'tl/(n,3n)': one(n3), 'tl/(n,4n)': one(n4), 'tl/nu-fission': (nuf, rep[p + 'nu_fission_rate_std']),
        'tl/inverse-velocity': one(rep[p + 'inverse_velocity'] * phi),
        'flux_an/flux': one(rep[p + 'scatter_flux']),
        'nsc/nu-scatter': one(np.swapaxes(nsr, 1, 2)[..., None]),
        'p1/nu-scatter': one(np.stack([phi, rep[p + 'p1_nu_scatter_rate']], axis=2)),
        'p1/scatter': one(np.stack([phi, rep[p + 'p1_scatter_rate']], axis=2)),
        'chi_in/prompt-nu-fission': one(den[:, None]),
        'chi_out/prompt-nu-fission': one(rep[p + 'chi_prompt'] * den[:, None]),
        'dg/delayed-nu-fission': one(dnf.sum(axis=2)),
        'dg/decay-rate': one(rep[p + 'lambda_region'] * dnf.sum(axis=2)),
        'dnf/delayed-nu-fission': one(dnf),
        'moments/flux': one(rep['PL/moments_flux']), 'moments/total': one(rep['PL/moments_total']),
        'p1sc/nu-scatter': one(np.swapaxes(rep['PL/p1_scatter'], 1, 2)),
    }
    axes = {'tl': (1,), 'flux_an': (1,), 'chi_out': (1,), 'p1': (1,), 'moments': (1,),
            'nsc': (1, 2), 'p1sc': (1, 2), 'dnf': (2,), 'chi_in': (), 'dg': ()}
    return {k: (_msr_to_asc(m, axes[k.split('/')[0]]), _msr_to_asc(s, axes[k.split('/')[0]]))
            for k, (m, s) in out.items()}


def _split(rng, zt, nr=NR):
    """The RZ raw tallies: each slice's tally split over nr rings with
    positive weights summing to 1 (per tally, per bin), std by sqrt(weight);
    chi_in and chi_out share one weight per cell (so chi stays normalized)."""
    nz = zt['tl/flux'][0].shape[0]
    base = 0.2 + rng.random((nz, nr))
    wc = base / base.sum(axis=1, keepdims=True)
    out = {}
    for k, (m, s) in zt.items():
        rest = m.shape[1:]
        if k.startswith('chi_'):
            w = np.broadcast_to(wc.reshape((nz, nr) + (1,) * len(rest)), (nz, nr) + rest)
        else:
            v = base.reshape((nz, nr) + (1,) * len(rest)) * (1.0 + 0.1 * rng.random((nz, nr) + rest))
            w = v / v.sum(axis=1, keepdims=True)
        mm = (m[:, None] * w).reshape((nz * nr,) + rest)
        ss = (s[:, None] * np.sqrt(w)).reshape((nz * nr,) + rest)
        out[k] = (mm, ss)
    return out


def _arrays_of(raw, key):
    tmp = {}
    for s in STRUCTS:
        tmp.update({f'{key}/{s}/{k}': v for k, v in TM.rz_layout_arrays(raw, s).items()})
    TM.apply_d4_prime(tmp, key)
    return tmp


_C3_CACHE: dict = {}


def c3_truth(seed):
    """A synthetic msre-c3 replica (as replica_arrays returns it)."""
    if seed not in _C3_CACHE:
        rep, meta = TT.truth(seed)
        TT._add_plane(rep, meta)
        zt = _zt_from_truth(rep)
        keep = {k: v for k, v in rep.items() if not k.startswith(('Z/', 'XZ/'))
                or k.endswith(('axial_current', 'axial_current_std'))}
        keep.update(_arrays_of(zt, 'Z'))
        rzt = _split(np.random.default_rng(seed + 7), zt)
        keep.update(_arrays_of(rzt, 'RZ'))
        for k, (m, s) in rzt.items():
            keep[f'RZT/{k}'], keep[f'RZT/{k}_std'] = m, s
        for k, (m, _) in zt.items():
            keep[f'ZT/{k}'] = m
        meta = dict(meta, rz={k: v['rz_id'] for k, v in C3_ROLES_IDS.items()})
        _C3_CACHE[seed] = (keep, meta)
    rep, meta = _C3_CACHE[seed]
    return {k: np.array(v, copy=True) for k, v in rep.items()}, json.loads(json.dumps(meta))


@pytest.fixture
def c3world(tmp_path, monkeypatch, fake_openmc):  # noqa: F811
    br = tmp_path / 'build_record.json'
    TT.write_json(br, {'synthetic': True})
    monkeypatch.setitem(TM.PINS, 'build_record_sha256', TT.sha256(br))
    state = {'mutate': {}}

    def fake_replica_arrays(run):
        seed = run['spec']['budget']['seed']
        rep, meta = c3_truth(seed)
        for fn in state['mutate'].get(seed, ()):
            fn(rep, meta)
        return rep, meta
    monkeypatch.setattr(TM, 'replica_arrays', fake_replica_arrays)
    return types.SimpleNamespace(tmp=tmp_path, br=br, state=state)


def _c3_runs(w, seeds=TT.SEEDS):
    over = {'deck_profile': TM.profile_record('msre-c3'), 'plane_moments': TT.PL_SPEC_STUB,
            'rz': {'mesh': TM.profile_record('msre-c3')['rz_mesh'], 'tallies': C3_ROLES_IDS}}
    return [TT._make_run(w.tmp, s, spec_over=over, deck=C3) for s in seeds]


def _export(w, runs, name='export', phase=None):
    out = w.tmp / name
    args = ['export', '--run-dir', *map(str, runs), '--out-dir', str(out),
            '--build-record', str(w.br)]
    if phase:
        args += ['--phase', phase]
    return TM.main(args), out


def _check(w, ex, monkeypatch, name='check', phase=None):
    monkeypatch.setitem(sys.modules, 'openmc', None)
    monkeypatch.setitem(sys.modules, 'h5py', None)
    out = w.tmp / name
    args = ['check', '--export-dir', str(ex), '--out-dir', str(out)]
    if phase:
        args += ['--phase', phase]
    rc = TM.main(args)
    rec = json.loads((out / 'check.json').read_text()) if (out / 'check.json').is_file() else None
    return rc, rec


def test_c3_synthetic_truth_is_consistent():
    """Control: the RZ ring sums reproduce the Z raw tallies and the RZ moments'
    ring sums the plane moments; the kept RZ fluxes are positive."""
    rep, _ = c3_truth(TT.SEEDS[0])
    for k in [k for k in rep if k.startswith('ZT/')]:
        assert rel(TM.ring_sum(rep['RZT/' + k[3:]], NR), rep[k]) <= 1e-14, k
    assert np.all(rep['RZ/CASMO-8/flux'] > 0)


def test_c3_export_and_check_on_synthetic_replicas(c3world, monkeypatch):
    """B2a-2 on synthetic replicas: export exits 0 with six artifacts (the
    'z' and 'rz' sets per structure), the 'rz' sets on the kept slices and
    all 18 rings with r_edges_cm of D2, D_z and the msre-c3 'rz'
    approximations, rz/rz_plane.npz and export.json 'rz' with the mask
    counts; check exits 0 with E1, E2, E3, E4 (a)-(e), E6, E8, E10 true,
    E4(b) holding flux and nu-fission rate (MI-18) and E4(e) its three parts."""
    runs = _c3_runs(c3world)
    rc, ex = _export(c3world, runs)
    assert rc == 0
    rec = json.loads((ex / 'export.json').read_text())
    assert [(a['layout'], a['structure']) for a in rec['artifacts']] == (
        [('z', s) for s in STRUCTS] + [('rz', s) for s in STRUCTS])
    k0, k1 = rec['truncation']['z']['k0'], rec['truncation']['z']['k1']
    assert (k0, k1) == TT.Z_KEPT
    for s in STRUCTS:
        st = surrogate.read(ex / f'surrogate_rz_{s.lower()}')
        assert st.layout == 'rz' and np.array_equal(st.r_edges_cm, CARD_R)
        assert st.n_regions == (k1 - k0 + 1) * NR and st.D_z is not None
        assert list(st.approximations) == list(TM.MSRE_RZ_APPROXIMATIONS)
        assert np.array_equal(st.z_edges_cm, [CARD_Z[k] for k in range(k0, k1 + 2)])
        zt = surrogate.read(ex / f'surrogate_z_{s.lower()}')
        assert zt.D_z is None and zt.r_edges_cm is None
        assert list(st.provenance['domain']['kept_regions_of_mesh']['regions']) == [k0 * NR,
                                                                              (k1 + 1) * NR - 1]
    assert rec['rz']['file'] == 'rz/rz_plane.npz' and rec['rz']['n_rings'] == 18
    assert rec['rz']['k0'] == k0 and rec['rz']['k1'] == k1
    assert set(rec['rz']['mask_counts_per_group']) == set(STRUCTS)
    with np.load(ex / 'rz' / 'rz_plane.npz', allow_pickle=False) as z:
        assert np.array_equal(z['r_edges_cm'], CARD_R)
        assert z['CASMO-2__D_z'].shape == ((k1 - k0 + 1) * NR, 2)
    rc, chk = _check(c3world, ex, monkeypatch)
    assert rc == 0, chk and chk['verdicts']
    assert all(chk['verdicts'].values())
    e4 = chk['results']['E4']
    assert e4['verdict_parts'] == ['a', 'a_openmc_mgxs', 'b', 'c', 'd', 'e']
    for row in e4['replicas']:
        assert set(row['b']) == {'flux', 'nu_fission_rate'}
        assert set(row['pass']) == {'a', 'a_openmc_mgxs', 'b', 'c', 'd', 'e'}
        assert row['max']['e'] <= 1e-10 and row['max']['b'] <= 1e-10
        assert any(k.startswith('RZ/') for k in row['a'])
    assert e4['e_plane']['pass'] is True and e4['e_plane']['max'] <= 1e-10
    assert len(chk['results']['E3']['artifacts']) == 6
    assert chk['results']['reported']['rz_plane']['rebuild_equal'] is True


@pytest.mark.parametrize('q', ['nu_fission_rate', 'flux'])
def test_c3_check_e4b_judges_flux_and_nu_fission(c3world, monkeypatch, q):
    """MI-18: one RZ cell's CASMO-8 nu-fission rate (or flux) off by 1e-6
    relative fails E4(b) at its own value (exit 1, E4 false); E4(e), which
    reads the raw tallies, is unchanged."""
    seed = TT.SEEDS[1]
    r = 30 * NR + 4

    def bump(rep, meta):
        rep[f'RZ/CASMO-8/{q}'][r, 2] *= 1.0 + 1e-6
    c3world.state['mutate'][seed] = [bump]
    runs = _c3_runs(c3world)
    rc, ex = _export(c3world, runs)
    assert rc == 0
    rc, chk = _check(c3world, ex, monkeypatch)
    assert rc == 1 and chk['verdicts']['E4'] is False
    rep, _ = c3_truth(seed)
    bumped = rep[f'RZ/CASMO-8/{q}'].copy()
    bumped[r, 2] *= 1.0 + 1e-6
    want = max(rel(TM.ring_sum(bumped, NR)[:, g], rep[f'Z/CASMO-8/{q}'][:, g]) for g in range(8))
    row = [x for x in chk['results']['E4']['replicas'] if x['seed'] == seed][0]
    assert row['b'][q] == pytest.approx(want, rel=1e-6) and row['b'][q] > 1e-8
    assert row['pass']['b'] is False and row['pass']['e'] is True


def test_c3_export_refuses_a_kept_cell_without_flux(c3world, capsys):
    """RZ-3: a kept RZ cell with zero tracklength flux in one CASMO-8 group
    refuses the export (exit 2), naming the cell."""
    seed = TT.SEEDS[0]
    r = 40 * NR + 13

    def zero(rep, meta):
        rep['RZ/CASMO-8/flux'][r, 5] = 0.0
    c3world.state['mutate'][seed] = [zero]
    rc, ex = _export(c3world, _c3_runs(c3world))
    err = capsys.readouterr().err
    assert rc == 2 and not (ex / 'manifest.json').exists()
    assert 'RZ-3: kept RZ cell ring 13, slice 40' in err and 'group 5' in err, err


@pytest.mark.parametrize('phase,task', [('R4b2a', NEW_TASK), ('R4b2b', NEW_TASK),
                                        ('P6b', OLD_TASK)])
def test_c3_records_name_the_task_of_their_phase(c3world, monkeypatch, phase, task):
    """B2a-6 / D8: export.json, its manifest, rz_plane.npz's metadata,
    check.json and its manifest name TASK-20261201-01 for R4b2a and R4b2b
    and TASK-20261015-01 for any other phase (MI-16)."""
    runs = _c3_runs(c3world)
    rc, ex = _export(c3world, runs, phase=phase)
    assert rc == 0
    for f in ('export.json', 'manifest.json'):
        d = json.loads((ex / f).read_text())
        assert d['task'] == task and d['phase'] == phase, f
    with np.load(ex / 'rz' / 'rz_plane.npz', allow_pickle=False) as z:
        assert json.loads(str(z['metadata']))['task'] == task
    with np.load(ex / 'plane' / 'plane.npz', allow_pickle=False) as z:
        assert json.loads(str(z['metadata']))['task'] == task
    rc, chk = _check(c3world, ex, monkeypatch, phase=phase)
    assert rc == 0 and chk['task'] == task
    assert json.loads((c3world.tmp / 'check' / 'manifest.json').read_text())['task'] == task


# ======================================================================= kill map
# Tool mutants (card B2a-7 and the implementer's MI list), each with the tests that kill
# it in the default suite (G: also by the openmc generate tests, owl):
#   MB2a-1  RZ region order iz + 192 ir: test_ring_sum_and_rz_raw_ring_sums,
#           test_e4b_rz_sums_over_the_rings, test_rz_tally_arrays_region_is_the_flat_mesh_bin,
#           test_c3_export_and_check_on_synthetic_replicas
#   MB2a-2  an RZ tally left on the Z mesh: test_rz_tally_arrays_refuses_another_mesh
#           [Z mesh for an RZ tally]; G test_generate_c3_tallies_are_c2s_plus_the_rz_mirror
#   MB2a-5  E4(b) summing over z: test_e4b_rz_sums_over_the_rings, the c3 check tests
#   MB2a-6  fallback at rse > 0.5: test_radial_fallback_d5
#   MB2a-7  msre-c2's profile_record gaining a key: test_base_profile_records_are_byte_identical
#   MB2a-9  D4' on the RZ analog flux: test_rz_d4_prime_uses_the_tracklength_flux
#   MB2a-10 phi grid (0, 6.283185): test_rz_mesh_is_d2, test_rz_tally_arrays_refuses_another_mesh
#           [phi 6.283185], test_msre_c3_profile_record; G test_generate_c3_inputs_and_the_rz_mesh
#   MB2a-11 E4(e) relative to a signed max: test_e4e_compare_uses_the_abs_max_denominator
#   MB2a-13 |J_z| test against the group-wide maximum: test_axial_d_j_rule_is_ring_wise_not_group_wide
#   MB2a-14 interpolation over D_J: test_axial_d_sigma_tr_rule_and_interpolation_on_sigma_tr
#   MB2a-15 D_z written into a 'z' set: test_c3_export_and_check_on_synthetic_replicas (the z
#           sets read without D_z; a 'z' set with D_z is refused by V1, tests/test_surrogate_rz.py)
#   MB2a-16 70.168 dropped: test_rz_mesh_is_d2, test_rz_tally_arrays_refuses_another_mesh
#           [17 rings], test_c3_export_and_check_on_synthetic_replicas; G the generate tests
#   MI-1..MI-6  test_rz_layout_arrays_are_openmc_mgxs_formulas (each structure)
#   MI-7    test_ring_sum_and_rz_raw_ring_sums
#   MI-8    test_axial_d_end_rule_takes_the_nearest_resolved_value
#   MI-9    test_axial_d_sigma_tr_rule_and_interpolation_on_sigma_tr
#   MI-10   test_axial_d_one_replica_has_no_se_rule
#   MI-11   test_radial_fallback_d5 (rse exactly 0.05 kept)
#   MI-12   test_rz_kept_and_rz3, test_c3_export_refuses_a_kept_cell_without_flux
#   MI-13   test_rz_tally_arrays_refuses_another_mesh[Z mesh for an RZ tally]
#   MI-16   test_decks_phases_and_tasks_are_d1_and_d8, test_c3_records_name_the_task_of_their_phase
#   MI-17   test_rz_kept_and_rz3, test_c3_export_and_check_on_synthetic_replicas
#   MI-18   test_c3_check_e4b_judges_flux_and_nu_fission[nu_fission_rate]
# The test author's own (run on exports of 7f1143d2, 2026-12-09):
#   MB2a-1b rz_tally_arrays flat bin read as iz + 192 ir:
#           test_rz_tally_arrays_region_is_the_flat_mesh_bin
#   OM-1    rz_tally_arrays _std from the mean: test_rz_tally_arrays_region_is_the_flat_mesh_bin
#   OM-2    J rule |J_z| <= 0.05 max: test_axial_d_j_rule_against_the_ring_maximum[0.05-False]
#   OM-3    E4(e) non-finite placement ignored: test_e4e_compare_uses_the_abs_max_denominator
#   OM-4    D5 fallback std without the 1/sigma_t: test_radial_fallback_d5
#   OM-7    task_of's default the new task: test_decks_phases_and_tasks_are_d1_and_d8,
#           test_c3_records_name_the_task_of_their_phase[P6b]
#   OM-8    one-replica resolved D_z_std from the NaN replica se:
#           test_axial_d_one_replica_has_no_se_rule
#   OM-9    RZ mesh origin unchecked: test_rz_tally_arrays_refuses_another_mesh[origin off the axis]
#   OM-10   RZ-3 accepting a zero flux: test_rz_kept_and_rz3,
#           test_c3_export_refuses_a_kept_cell_without_flux
#   OM-11   interpolated D_z_std without the neighbour rse:
#           test_axial_d_sigma_tr_rule_and_interpolation_on_sigma_tr
#   OM-12   beta_region over 2 x nu-fission: test_rz_layout_arrays_are_openmc_mgxs_formulas
