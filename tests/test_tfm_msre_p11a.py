"""TASK-20261012-04 P11a (card addendum 2026-11-20, B3): ``tools/tfm_msre.py``
with the salt variants Sc, Sp, Sa, Sb of deck c2.

A variant deck enters the eigen and delayed-column paths only through its
variant record (``--deck-record``, the corrections.json that
``scripts/msre_deck_c1.py generate --variant c2-...`` writes, sha256 pinned
by the tool); every spec, run record, export, bank record and gate record of
a variant carries ``deck_variant`` and ``of_record`` false; c2's default
path writes what it wrote at master. The four variants are regenerated here
into tmp (the ``salt_variants`` fixture of ``test_msre_deck_c1``), so every
test that needs one needs the openmc Python package (the generator imports
it) and skips in the CI venv.

What is checked, against this module's own expectations:

1. The pins: the tool's ``VARIANT_RECORD_PINS`` are the regenerated
   records' sha256; the salt-baseline budget is I5's (2e5 x 250, 50
   inactive, seed 1, the IFP and decay tallies, build necluster; card B3)
   and the other budgets are unchanged.
2. ``load_deck_record`` accepts each variant with its own deck (materials
   11 and 32 differing from c2) and refuses a forged record, another
   variant's record, a changed geometry, an extra or missing file, a third
   material changed (with the forged record pinned, so the material check
   itself is reached), a record naming a changed geometry, a record whose
   parent is not c2, another kind, another variant name, no file.
3. ``eigen generate``: a variant spec is never of record, names its record
   and whether the budget conforms, and differs from c2's spec of the same
   arguments only in the deck; c2's spec of the neutrality budget equals
   the spec of master ``2ec05de`` (normalized digest pinned here from the
   master tool, ``generated``, ``host``, ``tool`` and ``deck_dir`` aside)
   and has no ``deck_variant``; the salt-baseline budget only on a variant
   with ``--tallies baseline``.
4. ``eigen run`` (stubbed OpenMC, ``test_tfm_msre_p3a.Run``), ``eigen
   export`` (``test_tfm_msre_p2.ToolRun``), ``eigen analyze``
   (``test_tfm_msre_p3a.Analyze``; XB1 against a stand-in salt-baseline
   reading, z computed here), ``delayed-columns generate|export|merge``
   (``test_tfm_msre_p7.World``, ``DCRun``, ``Merge``): the variant entry is
   carried, ``of_record`` is false, and a variant without its record, with
   another record, a c2 run with a record, a c2 bank record with a variant
   deck (and the reverse), kernels of two decks are refused.
5. ``salt_baseline_values`` refuses a run of c2, of another variant, of
   another budget or tally set, or not conforming; ``variant_bank_spec``
   refuses a statepoint of another deck, budget or seed.
6. ``salt record`` on the regenerated variants: exit 0, SV1, SV2-SV6, SV8
   pass; SF1 (the factor 1.55 and s) and SF7 equal this module's
   arithmetic; the deck and record sha256 are the pins; refusals.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import shutil
import statistics
from pathlib import Path

import pytest

import test_msre_deck_c1 as DK
import test_tfm_msre_p2 as P2T
import test_tfm_msre_p3a as P3AT
import test_tfm_msre_p7 as P7T
from msrnoise.tfm import validate as V

TM = P2T.TM                 # tools/tfm_msre.py as test_tfm_msre_p2 loads it (one instance)
ROOT = Path(__file__).resolve().parents[1]
C2_DECK = ROOT / 'reactors' / 'MSRE-OpenMC_c2'
HAVE_OPENMC = importlib.util.find_spec('openmc') is not None
needs_openmc = pytest.mark.skipif(not HAVE_OPENMC, reason='openmc is not importable (CI venv)')
pytestmark = pytest.mark.filterwarnings('ignore:Another .* instance already exists with id')

write_json, sha256 = P2T.write_json, P2T.sha256
SALT_VARIANTS = DK.SALT_VARIANTS
salt_variants = DK.salt_variants          # the module-scoped regeneration fixture

# card B3: the salt-baseline budget is P1 I5's (2e5 x 250, 50 inactive, seed 1)
SALT_BASELINE = {'particles': 200000, 'batches': 250, 'inactive': 50}
BUDGETS_BEFORE = {'pilot': {'particles': 100000, 'batches': 30, 'inactive': 10},
                  'production': {'particles': 100000, 'batches': 150, 'inactive': 50},
                  'neutrality': {'particles': 20000, 'batches': 20, 'inactive': 10}}
# SV7: c2's neutrality spec (seed 1, --tallies ifp, --build necluster) as the
# master tool 2ec05de writes it, normalized (generated, host, tool, deck_dir
# and inputs_sha256 dropped; sorted keys, compact JSON), and its run inputs
# (tallies.xml as openmc OPENMC_OF_THE_PINS writes it); the test author ran
# the master tool from `git archive 2ec05de` on the .venv openmc.
C2_NEUTRALITY_SPEC_DIGEST = '421fb0fc45187ae708349101c718357bb30db2cfde07db958074e0faa501fe06'
C2_NEUTRALITY_INPUTS = {
    'geometry.xml': 'da7856185cd9fed09bae01501087630d6ef19a74f8fed99adfc76a39ec80cefe',
    'materials.xml': 'fcd663ab63b985a2e07de040b4392cf3d27fc9d4cc5f2dac0722fd7d1f2d9518',
    'settings.xml': '067c2142987693b9f6daef2aa4d300b87a0c01d2a2dc065699d955c5441e1a04',
    'tallies.xml': 'ec018514eb4d24abf371a00ce17516770a4753b09d637d690c0e1ae2d2cf820b'}
VOLATILE = ('generated', 'host', 'tool', 'deck_dir')
DIGEST_DROPS = VOLATILE + ('inputs_sha256',)
OPENMC_OF_THE_PINS = '0.16.1.dev53+g1f95c65b9'   # tallies.xml is openmc's XML writer's


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    """The code under test runs git (tool records): no inherited GIT_*
    variable may reach it."""
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


def _normalized(spec: dict) -> str:
    s = {k: v for k, v in spec.items() if k not in DIGEST_DROPS}
    return hashlib.sha256(json.dumps(s, sort_keys=True, separators=(',', ':')).encode()
                          ).hexdigest()


def _rec(salt_variants, v) -> Path:
    return DK._variant(salt_variants, v)['record'] / 'corrections.json'


def _deck(salt_variants, v) -> Path:
    return DK._variant(salt_variants, v)['deck']


def _entry(salt_variants, v) -> dict:
    return TM._variant_entry(TM.load_deck_record(_rec(salt_variants, v)))


def _same_entry(got: dict, want: dict) -> bool:
    """A deck_variant entry as written, the record path aside (necluster
    outputs scrub the home directory to '~')."""
    strip = lambda e: {k: ({kk: vv for kk, vv in v.items() if kk != 'path'}
                           if k == 'record' else v) for k, v in e.items()}
    return strip(got) == strip(want) and got['record']['sha256'] == want['record']['sha256']


def _copy_deck(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def _forge(rec_path: Path, dst: Path, mp, fn) -> Path:
    """A record edited by fn, written to dst and made the tool's pin for its
    variant (so the checks behind the pin are reached)."""
    rec = json.loads(rec_path.read_text())
    fn(rec)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(rec, indent=1))
    v = rec.get('variant')
    mp.setattr(TM, 'VARIANT_RECORD_PINS', {**TM.VARIANT_RECORD_PINS, v: sha256(dst)})
    return dst


# ================================================================ 1. the pins

def test_budgets_and_constants_are_the_cards():
    """Card B3: the salt-baseline budget 2e5 x 250 with 50 inactive, seed 1,
    the IFP and decay tallies (P1 I5's global set), build necluster; the
    stage-1 k band [0.85, 1.15] (B4); the four variants; the other budgets as
    before P11a; the variants vary materials 11 and 32 only."""
    assert TM.EIGEN_BUDGETS['salt-baseline'] == SALT_BASELINE
    for k, v in BUDGETS_BEFORE.items():
        assert TM.EIGEN_BUDGETS[k] == v, k
    assert set(TM.EIGEN_BUDGETS) == {*BUDGETS_BEFORE, 'salt-baseline'}
    assert TM.SALT_BASELINE_BUDGET == 'salt-baseline' and TM.SALT_BASELINE_SEED == 1
    assert TM.SALT_BASELINE_BUILD == 'necluster' == TM.C.NECLUSTER_BUILD_NAME
    assert tuple(TM.SALT_BASELINE_K_BAND) == (0.85, 1.15)
    assert TM.SALT_VARIANTS == SALT_VARIANTS
    assert tuple(TM.C2_MATERIAL_IDS_VARIED) == (11, 32)
    assert set(TM.eigen_tallies({}, 'baseline')) == {'ifp', 'ifp_dg', 'decay'}
    assert TM.BASELINE_TALLIES == ('ifp', 'ifp_dg', 'decay')
    assert set(TM.eigen_tallies({}, 'ifp')) == {'ifp', 'ifp_dg'}
    assert TM.TALLY_SETS == ('full', 'ifp', 'baseline')


@needs_openmc
def test_variant_record_pins_are_the_regenerated_records(salt_variants):
    """The tool's VARIANT_RECORD_PINS equal the sha256 of the records this
    module regenerated (and test_msre_deck_c1's pins)."""
    assert TM.VARIANT_RECORD_PINS == DK.VARIANT_RECORD_SHA256
    for v in SALT_VARIANTS:
        assert sha256(_rec(salt_variants, v)) == TM.VARIANT_RECORD_PINS[v], v


# ================================================================ 2. load_deck_record

@needs_openmc
@pytest.mark.parametrize('variant', SALT_VARIANTS)
def test_load_deck_record_accepts_the_variant(salt_variants, variant):
    deck, rec = _deck(salt_variants, variant), _rec(salt_variants, variant)
    vi = TM.load_deck_record(rec, deck)
    assert vi['variant'] == variant and vi['card_id'] == DK.VARIANT_CARD_ID[variant]
    assert vi['record']['sha256'] == DK.VARIANT_RECORD_SHA256[variant]
    assert vi['deck_sha256'] == {n: sha256(deck / n) for n in TM.DECK_FILES}
    assert vi['deck']['materials_differing'] == [11, 32]
    assert vi['deck']['sha256_equal_pins'] is True
    assert {n: f['sha256'] for n, f in vi['deck']['files'].items()} == vi['deck_sha256']
    e = TM._variant_entry(vi, conforms=True)
    assert e['of_record'] is False and e['budget_conforms'] is True
    assert e['record'] == vi['record'] and e['variant'] == variant


def _case_forged(sv, tmp, mp):
    p = tmp / 'forged' / 'corrections.json'
    p.parent.mkdir(parents=True)
    rec = json.loads(_rec(sv, 'c2-sa').read_text())
    rec['definition'] += ' '
    p.write_text(json.dumps(rec, indent=1))
    return p, _deck(sv, 'c2-sa'), 'is not the pinned record'


def _case_other_variant(sv, tmp, mp):
    return _rec(sv, 'c2-sa'), _deck(sv, 'c2-sb'), 'differ from the record'


def _case_geometry(sv, tmp, mp):
    d = _copy_deck(_deck(sv, 'c2-sa'), tmp / 'deck')
    with open(d / 'geometry.xml', 'a') as f:
        f.write('<!-- x -->\n')
    return _rec(sv, 'c2-sa'), d, 'differ from the record'


def _case_extra_file(sv, tmp, mp):
    d = _copy_deck(_deck(sv, 'c2-sa'), tmp / 'deck')
    (d / 'model.xml').write_text('<model/>\n')
    return _rec(sv, 'c2-sa'), d, 'beside the five deck files'


def _case_missing_file(sv, tmp, mp):
    d = _copy_deck(_deck(sv, 'c2-sa'), tmp / 'deck')
    (d / 'plots.xml').unlink()
    return _rec(sv, 'c2-sa'), d, 'differ from the record'


def _case_third_material(sv, tmp, mp):
    d = _copy_deck(_deck(sv, 'c2-sa'), tmp / 'deck')
    p = d / 'materials.xml'
    p.write_text(DK._edit_block(p.read_text(), DK.INOR8, lambda b: b.replace(
        'value="8.7745"', 'value="8.7746"')))
    want = {n: sha256(d / n) for n in TM.DECK_FILES}
    r = _forge(_rec(sv, 'c2-sa'), tmp / 'rec' / 'corrections.json', mp,
               lambda rec: rec['deck'].update(sha256=want))
    return r, d, 'materials [11, 16, 32] differ from c2'


def _case_record_geometry(sv, tmp, mp):
    d = _copy_deck(_deck(sv, 'c2-sa'), tmp / 'deck')
    with open(d / 'geometry.xml', 'a') as f:
        f.write('<!-- x -->\n')
    want = {n: sha256(d / n) for n in TM.DECK_FILES}
    r = _forge(_rec(sv, 'c2-sa'), tmp / 'rec' / 'corrections.json', mp,
               lambda rec: rec['deck'].update(sha256=want))
    return r, d, "['geometry.xml'] differ from c2"


def _case_parent(sv, tmp, mp):
    r = _forge(_rec(sv, 'c2-sa'), tmp / 'rec' / 'corrections.json', mp,
               lambda rec: rec['parent']['c2']['sha256'].update({'materials.xml': '0' * 64}))
    return r, _deck(sv, 'c2-sa'), 'the parent is not deck c2'


def _case_kind(sv, tmp, mp):
    r = _forge(_rec(sv, 'c2-sa'), tmp / 'rec' / 'corrections.json', mp,
               lambda rec: rec.update(kind='msre deck corrections record'))
    return r, _deck(sv, 'c2-sa'), 'not a salt-variant record'


def _case_variant_name(sv, tmp, mp):
    r = _forge(_rec(sv, 'c2-sa'), tmp / 'rec' / 'corrections.json', mp,
               lambda rec: rec.update(variant='c2-sd'))
    return r, _deck(sv, 'c2-sa'), 'is not one of'


def _case_no_file(sv, tmp, mp):
    return tmp / 'none' / 'corrections.json', _deck(sv, 'c2-sa'), 'not found'


LOAD_REFUSALS = {
    'forged record (one byte)': _case_forged,
    "another variant's record": _case_other_variant,
    'geometry changed': _case_geometry,
    'an extra file in the deck': _case_extra_file,
    'a deck file missing': _case_missing_file,
    'a third material changed (record pinned)': _case_third_material,
    'record naming a changed geometry (pinned)': _case_record_geometry,
    'parent not c2 (pinned)': _case_parent,
    'another kind (pinned)': _case_kind,
    'another variant name (pinned)': _case_variant_name,
    'no record file': _case_no_file,
}


@needs_openmc
@pytest.mark.parametrize('case', list(LOAD_REFUSALS))
def test_load_deck_record_refusals(salt_variants, tmp_path, monkeypatch, case):
    rec, deck, why = LOAD_REFUSALS[case](salt_variants, tmp_path, monkeypatch)
    with pytest.raises(ValueError, match=why.replace('[', r'\[').replace(']', r'\]')):
        TM.load_deck_record(rec, deck)


# ================================================================ 3. eigen generate

def _egen(out, deck, *args, record=None):
    rec = [] if record is None else ['--deck-record', str(record)]
    return TM.main(['eigen', 'generate', '--deck', str(deck), '--out-dir', str(out),
                    '--build', 'necluster', *rec, *args])


def _spec(d: Path) -> dict:
    return json.loads((d / TM.EIGEN_SPEC_JSON).read_text())


@needs_openmc
def test_sv7_c2_default_path_equals_master(tmp_path, capsys):
    """SV7: c2's neutrality run directory (seed 1, --tallies ifp, necluster)
    is master's: the normalized spec digest and the four run inputs pinned
    from the master tool; of record; no deck_variant key."""
    out = tmp_path / 'c2'
    assert _egen(out, C2_DECK, '--budget', 'neutrality', '--seed', '1', '--tallies',
                 'ifp') == 0, capsys.readouterr().err
    import openmc
    spec = _spec(out)
    assert 'deck_variant' not in spec and spec['of_record'] is True
    names = [n for n in C2_NEUTRALITY_INPUTS
             if n != 'tallies.xml' or openmc.__version__ == OPENMC_OF_THE_PINS]
    for n in names:
        assert sha256(out / n) == C2_NEUTRALITY_INPUTS[n] == spec['inputs_sha256'][n], n
    assert _normalized(spec) == C2_NEUTRALITY_SPEC_DIGEST


@needs_openmc
@pytest.mark.parametrize('variant', SALT_VARIANTS)
def test_eigen_generate_variant_neutrality(salt_variants, tmp_path, capsys, variant):
    """A variant's neutrality run directory: geometry and materials the
    variant's bytes, settings and tallies c2's; the spec never of record
    (c2's of the same arguments is), deck_variant naming the pinned record,
    the deck's sha256 and budget_conforms true; every other spec key equal
    to c2's."""
    deck, rec = _deck(salt_variants, variant), _rec(salt_variants, variant)
    args = ('--budget', 'neutrality', '--seed', '1', '--tallies', 'ifp')
    assert _egen(tmp_path / 'v', deck, *args, record=rec) == 0, capsys.readouterr().err
    assert _egen(tmp_path / 'c2', C2_DECK, *args) == 0, capsys.readouterr().err
    v, c = _spec(tmp_path / 'v'), _spec(tmp_path / 'c2')
    for n in ('geometry.xml', 'materials.xml'):
        assert (tmp_path / 'v' / n).read_bytes() == (deck / n).read_bytes(), n
    for n in ('settings.xml', 'tallies.xml'):
        assert (tmp_path / 'v' / n).read_bytes() == (tmp_path / 'c2' / n).read_bytes(), n
    assert c['of_record'] is True and v['of_record'] is False
    dv = v['deck_variant']
    assert dv['variant'] == variant and dv['of_record'] is False
    assert dv['record']['sha256'] == DK.VARIANT_RECORD_SHA256[variant]
    assert dv['deck_sha256'] == {n: sha256(deck / n) for n in TM.DECK_FILES}
    assert dv['budget_conforms'] is True
    assert {n: f['sha256'] for n, f in v['deck']['files'].items()} == dv['deck_sha256']
    assert v['inputs_sha256']['materials.xml'] == dv['deck_sha256']['materials.xml']
    differ = {k for k in set(v) | set(c) if v.get(k) != c.get(k)} - set(VOLATILE)
    assert differ == {'of_record', 'deck_variant', 'deck', 'deck_sha256', 'inputs_sha256'}
    assert {n for n in c['inputs_sha256'] if c['inputs_sha256'][n] != v['inputs_sha256'][n]
            } == {'materials.xml'}


@needs_openmc
def test_eigen_generate_variant_production_is_never_of_record(salt_variants, tmp_path,
                                                              monkeypatch, capsys):
    """T4: the production budget, seed 1, full tallies, necluster (of record
    on c2) is not of record on a variant; it conforms; with 1000 particles it
    does not."""
    bl = P2T._generate_harness(monkeypatch, tmp_path, baseline_inactive=50)
    deck, rec = _deck(salt_variants, 'c2-sa'), _rec(salt_variants, 'c2-sa')
    base = ('--budget', 'production', '--seed', '1', '--baseline-record', str(bl),
            '--volumes', str(tmp_path / 'vol'))
    assert _egen(tmp_path / 'c2', C2_DECK, *base) == 0, capsys.readouterr().err
    assert _spec(tmp_path / 'c2')['of_record'] is True
    assert _egen(tmp_path / 'v', deck, *base, record=rec) == 0, capsys.readouterr().err
    s = _spec(tmp_path / 'v')
    assert s['of_record'] is False and s['deck_variant']['budget_conforms'] is True
    assert _egen(tmp_path / 'v2', deck, *base, '--particles', '1000', record=rec) == 0
    s = _spec(tmp_path / 'v2')
    assert s['of_record'] is False and s['deck_variant']['budget_conforms'] is False
    assert _egen(tmp_path / 'v3', deck, *base[:2], '--seed', '6', *base[4:], record=rec) == 0
    assert _spec(tmp_path / 'v3')['deck_variant']['budget_conforms'] is False


@needs_openmc
def test_eigen_generate_salt_baseline(salt_variants, tmp_path, capsys):
    """T7: the salt-baseline run directory of a variant: budget 2e5 x 250, 50
    inactive, seed 1, in the spec and settings.xml; tally set baseline with
    the IFP and decay tallies only (no mesh); conforms; never of record. Seed
    2 or 200 batches do not conform."""
    import xml.etree.ElementTree as ET
    deck, rec = _deck(salt_variants, 'c2-sp'), _rec(salt_variants, 'c2-sp')
    out = tmp_path / 'sb'
    assert _egen(out, deck, '--budget', 'salt-baseline', '--seed', '1', '--tallies', 'baseline',
                 record=rec) == 0, capsys.readouterr().err
    s = _spec(out)
    assert s['budget'] == SALT_BASELINE == s['budget_of_record']
    assert (s['settings']['particles'], s['settings']['batches'], s['settings']['inactive'],
            s['settings']['seed']) == (200000, 250, 50, 1)
    st = ET.parse(out / 'settings.xml').getroot()
    assert (st.findtext('particles').strip(), st.findtext('batches').strip(),
            st.findtext('inactive').strip(), st.findtext('seed').strip()) == (
        '200000', '250', '50', '1')
    assert s['tally_set'] == 'baseline' and s['meshes'] == {}
    assert sorted(s['tallies']) == ['decay', 'ifp', 'ifp_dg']
    assert all(t['mesh'] is None for t in s['tallies'].values())
    assert s['tallies']['decay']['scores'] == list(TM.B.EIGEN_TALLIES['decay'][3])
    assert s['volume_record'] is None and s['seeds_of_record'] == [1]
    assert s['of_record'] is False and s['deck_variant']['budget_conforms'] is True
    tal = ET.parse(out / 'tallies.xml').getroot()
    assert sorted(t.get('name') for t in tal.findall('tally')) == ['decay', 'ifp', 'ifp_dg']
    assert _egen(tmp_path / 's2', deck, '--budget', 'salt-baseline', '--seed', '2',
                 '--tallies', 'baseline', record=rec) == 0
    assert _spec(tmp_path / 's2')['deck_variant']['budget_conforms'] is False
    assert _egen(tmp_path / 's3', deck, '--budget', 'salt-baseline', '--seed', '1',
                 '--tallies', 'baseline', '--batches', '200', record=rec) == 0
    assert _spec(tmp_path / 's3')['deck_variant']['budget_conforms'] is False
    capsys.readouterr()


def _gen_refusal_c2_salt_baseline(sv, tmp, mp):
    return C2_DECK, None, ('--budget', 'salt-baseline', '--seed', '1', '--tallies', 'baseline'), \
        'is for salt-variant decks'


def _gen_refusal_salt_full(sv, tmp, mp):
    return _deck(sv, 'c2-sa'), _rec(sv, 'c2-sa'), ('--budget', 'salt-baseline', '--seed', '1'), \
        'takes --tallies baseline'


def _gen_refusal_salt_ifp(sv, tmp, mp):
    return _deck(sv, 'c2-sa'), _rec(sv, 'c2-sa'), ('--budget', 'salt-baseline', '--seed', '1',
                                                   '--tallies', 'ifp'), 'takes --tallies baseline'


def _gen_refusal_baseline_tallies(sv, tmp, mp):
    return _deck(sv, 'c2-sa'), _rec(sv, 'c2-sa'), ('--budget', 'neutrality', '--seed', '1',
                                                   '--tallies', 'baseline'), 'belongs to the'


def _gen_refusal_no_record(sv, tmp, mp):
    return _deck(sv, 'c2-sa'), None, ('--budget', 'neutrality', '--seed', '1', '--tallies',
                                      'ifp'), 'is not the deck of record c2'


def _gen_refusal_other_record(sv, tmp, mp):
    return _deck(sv, 'c2-sa'), _rec(sv, 'c2-sc'), ('--budget', 'neutrality', '--seed', '1',
                                                   '--tallies', 'ifp'), 'differ from the record'


def _gen_refusal_forged(sv, tmp, mp):
    p = tmp / 'forged.json'
    p.write_text(_rec(sv, 'c2-sa').read_text() + '\n')
    return _deck(sv, 'c2-sa'), p, ('--budget', 'neutrality', '--seed', '1', '--tallies',
                                   'ifp'), 'is not the pinned record'


def _gen_refusal_c2_record(sv, tmp, mp):
    return C2_DECK, _rec(sv, 'c2-sa'), ('--budget', 'neutrality', '--seed', '1', '--tallies',
                                        'ifp'), 'differ from the record'


GEN_REFUSALS = {
    'salt-baseline on c2': _gen_refusal_c2_salt_baseline,
    'salt-baseline with full tallies': _gen_refusal_salt_full,
    'salt-baseline with ifp tallies': _gen_refusal_salt_ifp,
    'baseline tallies on another budget': _gen_refusal_baseline_tallies,
    'variant deck without its record': _gen_refusal_no_record,
    "variant deck with another variant's record": _gen_refusal_other_record,
    'forged record': _gen_refusal_forged,
    'deck c2 with a variant record': _gen_refusal_c2_record,
}


@needs_openmc
@pytest.mark.parametrize('case', list(GEN_REFUSALS))
def test_eigen_generate_refusals(salt_variants, tmp_path, monkeypatch, capsys, case):
    """eigen generate exits 2 and writes no run directory (T1, T2, T3, T7)."""
    deck, rec, args, why = GEN_REFUSALS[case](salt_variants, tmp_path, monkeypatch)
    out = tmp_path / 'run'
    assert _egen(out, deck, *args, record=rec) == 2, case
    assert why in capsys.readouterr().err, case
    assert not out.exists()


# ================================================================ 4a. eigen run

def _variant_spec_dir(salt_variants, v, mp):
    """test_tfm_msre_p3a's run directory with the variant's deck_variant
    added to its spec."""
    orig = P3AT._spec_dir
    entry = _entry(salt_variants, v)

    def spec_dir(d, **kw):
        out = orig(d, **kw)
        s = json.loads((out / TM.EIGEN_SPEC_JSON).read_text())
        s['deck_variant'] = entry
        write_json(out / TM.EIGEN_SPEC_JSON, s)
        return out
    mp.setattr(P3AT, '_spec_dir', spec_dir)
    return entry


@needs_openmc
def test_eigen_run_of_a_variant_records_the_variant(salt_variants, tmp_path, monkeypatch,
                                                   capsys):
    """eigen run (OpenMC stubbed): a variant spec with its record runs and
    the run record carries the spec's deck_variant (never of record)."""
    entry = _variant_spec_dir(salt_variants, 'c2-sb', monkeypatch)
    fake = P3AT.Fake(tmp_path, monkeypatch)
    r = P3AT.Run(tmp_path, monkeypatch, fake,
                 extra=('--deck-record', str(_rec(salt_variants, 'c2-sb'))))
    assert r.rc == 0, capsys.readouterr().err
    assert r.rec['deck_variant'] == entry and r.rec['of_record'] is False


@needs_openmc
@pytest.mark.parametrize('case', ['no record', 'another record', 'c2 run with a record'])
def test_eigen_run_refusals(salt_variants, tmp_path, monkeypatch, capsys, case):
    """eigen run refuses a variant spec without its record or with another
    variant's, and a c2 spec given a record, before anything runs (exit 2,
    no run record)."""
    if case != 'c2 run with a record':
        _variant_spec_dir(salt_variants, 'c2-sb', monkeypatch)
    extra = {'no record': (), 'another record': ('--deck-record',
                                                 str(_rec(salt_variants, 'c2-sa'))),
             'c2 run with a record': ('--deck-record', str(_rec(salt_variants, 'c2-sa')))}[case]
    fake = P3AT.Fake(tmp_path, monkeypatch)
    r = P3AT.Run(tmp_path, monkeypatch, fake, extra=extra)
    err = capsys.readouterr().err
    assert r.rc == 2 and r.calls['run'] == 0 and r.rec is None, case
    assert {'no record': 'accepted only through its record',
            'another record': 'is the record of c2-sa',
            'c2 run with a record': 'this one is of deck c2'}[case] in err


# ================================================================ 4b. eigen export

def _variant_toolrun(salt_variants, tmp, mp, v='c2-sa'):
    run = P2T.ToolRun(tmp, mp)
    entry = _entry(salt_variants, v)
    p = run.run / TM.EIGEN_SPEC_JSON
    s = json.loads(p.read_text())
    s['deck_variant'] = entry
    s['deck']['files'] = {n: {'sha256': h} for n, h in entry['deck_sha256'].items()}
    write_json(p, s)
    return run, entry


def _eexport(run, *extra):
    return TM.main(['eigen', 'export', '--run-dir', str(run.run), '--out-dir', str(run.out),
                    '--volumes', str(run.vol), *extra])


@needs_openmc
def test_eigen_export_of_a_variant(salt_variants, tmp_path, monkeypatch, capsys):
    """T4: a variant's export manifest carries deck_variant and of_record
    false (the spec of the synthetic run says of record)."""
    run, entry = _variant_toolrun(salt_variants, tmp_path, monkeypatch)
    assert json.loads((run.run / TM.EIGEN_SPEC_JSON).read_text())['of_record'] is True
    assert _eexport(run, '--deck-record', str(_rec(salt_variants, 'c2-sa'))) == 0, \
        capsys.readouterr().err
    m = json.loads((run.out / 'manifest.json').read_text())
    assert m['deck_variant'] == entry and m['of_record'] is False


def test_eigen_export_of_c2_has_no_variant(tmp_path, monkeypatch, capsys):
    """T5: the c2 path's export manifest has no deck_variant key and keeps
    its of_record."""
    run = P2T.ToolRun(tmp_path, monkeypatch)
    assert _eexport(run) == 0, capsys.readouterr().err
    m = json.loads((run.out / 'manifest.json').read_text())
    assert 'deck_variant' not in m and m['of_record'] is True


@needs_openmc
@pytest.mark.parametrize('case', ['no record', 'another record', 'spec deck differs',
                                  'c2 run with a record'])
def test_eigen_export_refusals(salt_variants, tmp_path, monkeypatch, capsys, case):
    if case == 'c2 run with a record':
        run = P2T.ToolRun(tmp_path, monkeypatch)
    else:
        run, _ = _variant_toolrun(salt_variants, tmp_path, monkeypatch)
    if case == 'spec deck differs':
        p = run.run / TM.EIGEN_SPEC_JSON
        s = json.loads(p.read_text())
        s['deck']['files']['materials.xml']['sha256'] = '0' * 64
        write_json(p, s)
    extra = () if case == 'no record' else (
        '--deck-record', str(_rec(salt_variants, 'c2-sb' if case == 'another record'
                                  else 'c2-sa')))
    assert _eexport(run, *extra) == 2, case
    err = capsys.readouterr().err
    assert {'no record': 'accepted only through its record', 'another record': 'is the record of',
            'spec deck differs': "the spec's deck differs",
            'c2 run with a record': 'this one is of deck c2'}[case] in err
    assert not (run.out / 'manifest.json').exists()


# ================================================================ 4c. eigen analyze

def _xb_z(kbar, se, k0, sd0):
    return abs(kbar - k0) / math.sqrt(se ** 2 + sd0 ** 2)


def _neut_specs(tmp, entry):
    for lab in ('run_a', 'run_b'):
        d = tmp / lab
        d.mkdir(exist_ok=True)
        s = {'kind': 'msre eigen run spec', 'phase': 'TFM-MSRE P2'}
        if entry is not None:
            s['deck_variant'] = entry
        write_json(d / TM.EIGEN_SPEC_JSON, s)


def _variant_exports(tmp, entries, seeds=(901, 902), **kw):
    out = []
    for s, e in zip(seeds, entries):
        x = P3AT.nec_export(tmp, seed=s, **kw)
        if e is not None:
            x.edit(lambda m, e=e: m.update(deck_variant=e))
        out.append(x)
    return out


def _stub_baseline(mp, k, sd, entry, beta=0.0065, lam=3.2e-4):
    seen = []

    def sbv(run_dir, dvar):
        seen.append((Path(run_dir), dvar))
        return {'run_dir': str(run_dir), 'variant': entry['variant'],
                'statepoint': {'name': 'statepoint.250.h5', 'sha256': 's' * 64},
                'spec_sha256': 'p' * 64, 'run_record_sha256': 'r' * 64,
                'checks': {'lost_particles_zero': True}, 'pass': True,
                'k_combined': [k, sd], 'beta_eff': beta, 'lambda_eff_s': lam,
                'ifp_sd_first_order': {'beta_eff': 1e-5, 'lambda_eff_s': 1e-6},
                'build': {'name': 'necluster'}, 'site_label': 'necluster worker 2'}
    mp.setattr(TM, 'salt_baseline_values', sbv)
    return seen


@needs_openmc
@pytest.mark.parametrize('dk,reading,ok', [(0.00025, 'consistent', True),
                                            (0.00035, 'recorded (2 < z <= 3)', True),
                                            (0.00060, 'not consistent', False)])
def test_eigen_analyze_variant_xb1_against_its_baseline(salt_variants, tmp_path, monkeypatch,
                                                       capsys, dk, reading, ok):
    """T4, T6: variant replicas with their record and --xb1-baseline (the
    reading stubbed): the gate record carries deck_variant, of_record false,
    R6 not evaluated, XB1 against the variant's baseline with this module's
    z = |kbar - k_b| / sqrt(se^2 + sd_b^2) (se = sd/sqrt(R)), consistent at
    z <= 2, recorded at 2 < z <= 3, false above; the manifest names the
    baseline."""
    entry = _entry(salt_variants, 'c2-sc')
    _neut_specs(tmp_path, entry)
    ks = (0.9912, 0.9914)
    kbar, se = statistics.mean(ks), statistics.stdev(ks) / math.sqrt(2)
    seen = _stub_baseline(monkeypatch, kbar + dk, 1e-4, entry)
    exports = _variant_exports(tmp_path, [entry, entry])
    a = P3AT.Analyze(tmp_path, monkeypatch, exports=exports, ks=ks, baseline=None,
                     extra=['--deck-record', str(_rec(salt_variants, 'c2-sc')),
                            '--xb1-baseline', str(tmp_path / 'sb')])
    assert a.rc == 0, capsys.readouterr().err
    assert seen and seen[0][0] == tmp_path / 'sb' and seen[0][1] == entry
    z = _xb_z(kbar, se, kbar + dk, 1e-4)
    g = a.gates['XB1_k_vs_I5']
    assert g['evaluated'] is True and abs(g['z'] - z) <= 1e-12 * z
    assert g['pass'] is ok and g['reading'].startswith(reading)
    assert a.gates['R6_prompt_k']['evaluated'] is False
    assert _same_entry(a.analysis['deck_variant'], entry) and a.analysis['of_record'] is False
    assert _same_entry(a.man['deck_variant'], entry)
    assert a.man['inputs']['xb1_baseline']['variant'] == 'c2-sc'
    assert a.man['inputs']['xb1_baseline']['checks'] == {'lost_particles_zero': True}
    assert a.man['gate_summary']['XB1_k_vs_I5'] is ok
    capsys.readouterr()


@needs_openmc
def test_eigen_analyze_variant_gate_record_is_read(salt_variants, tmp_path, monkeypatch,
                                                  capsys):
    """SF10: a variant gate record with XB1 against its own baseline passes
    msrnoise's reader, with the of_record warning only."""
    entry = _entry(salt_variants, 'c2-sa')
    _neut_specs(tmp_path, entry)
    _stub_baseline(monkeypatch, 0.9913, 1e-4, entry)
    exports = _variant_exports(tmp_path, [entry, entry])
    a = P3AT.Analyze(tmp_path, monkeypatch, exports=exports, baseline=None,
                     extra=['--deck-record', str(_rec(salt_variants, 'c2-sa')),
                            '--xb1-baseline', str(tmp_path / 'sb')])
    assert a.rc == 0, capsys.readouterr().err
    gr = V.load_gate_record(a.d, sha256(a.d / 'manifest.json'))
    assert gr.record.refusals == [] and gr.record.warnings == ['gate_record_of_record']
    capsys.readouterr()


@needs_openmc
def test_eigen_analyze_variant_of_production_replicas_is_never_of_record(
        salt_variants, tmp_path, monkeypatch, capsys):
    """T4: five production replicas (seeds 1-5, each of record), a neutrality
    pair of record and XB1 evaluated make c2's gate record of record (the
    control, with the P1 baseline record); the same replicas of a variant,
    with its record and its salt-baseline, give a gate record not of
    record."""
    seeds, ks = (1, 2, 3, 4, 5), (0.9911, 0.9912, 0.9913, 0.9914, 0.9915)
    c2 = P3AT.Analyze(tmp_path / 'c2', monkeypatch, seeds=seeds, ks=ks,
                      budget_name='production', of_record=True, neut_of_record=True)
    assert c2.rc == 0, capsys.readouterr().err
    assert c2.analysis['of_record'] is True and 'deck_variant' not in c2.analysis
    entry = _entry(salt_variants, 'c2-sp')
    t = tmp_path / 'v'
    t.mkdir()
    _neut_specs(t, entry)
    _stub_baseline(monkeypatch, 0.9913, 1e-4, entry)
    exports = _variant_exports(t, [entry] * 5, seeds=seeds, budget_name='production',
                               of_record=True)
    a = P3AT.Analyze(t, monkeypatch, exports=exports, ks=ks, baseline=None,
                     neut_of_record=True,
                     extra=['--deck-record', str(_rec(salt_variants, 'c2-sp')),
                            '--xb1-baseline', str(t / 'sb')])
    assert a.rc == 0, capsys.readouterr().err
    assert a.gates['XB1_k_vs_I5']['evaluated'] is True
    assert a.analysis['of_record'] is False and a.man.get('of_record', False) is False
    capsys.readouterr()


def _an_case(case, sv, tmp, mp):
    """(exports, neutrality deck entry, extra args, baseline record?, message)."""
    sa, sb = _entry(sv, 'c2-sa'), _entry(sv, 'c2-sb')
    ra, rb = str(_rec(sv, 'c2-sa')), str(_rec(sv, 'c2-sb'))
    xb = ['--xb1-baseline', str(tmp / 'sb')]
    if case == 'variant replicas with the c2 baseline record':
        return [sa, sa], sa, ['--deck-record', ra], 'card', "--baseline-record is c2's"
    if case == 'variant replicas without their record':
        return [sa, sa], sa, [], None, 'accepted only through its record'
    if case == "variant replicas with another variant's record":
        return [sa, sa], sa, ['--deck-record', rb], None, 'is the record of c2-sb'
    if case == 'c2 replicas with a record':
        return [None, None], None, ['--deck-record', ra], 'card', 'are for salt-variant replicas'
    if case == 'c2 replicas with an xb1 baseline':
        return [None, None], None, xb, 'card', 'are for salt-variant replicas'
    if case == 'replicas of two variants':
        return [sa, sb], sa, ['--deck-record', ra], None, 'more than one deck variant'
    if case == 'a variant and a c2 replica':
        return [sa, None], sa, ['--deck-record', ra], None, 'more than one deck variant'
    if case == 'neutrality runs of another deck':
        return [sa, sa], sb, ['--deck-record', ra], None, 'is of another deck'
    if case == 'neutrality runs of c2':
        return [sa, sa], None, ['--deck-record', ra], None, 'is of another deck'
    raise AssertionError(case)


AN_REFUSALS = ['variant replicas with the c2 baseline record',
               'variant replicas without their record',
               "variant replicas with another variant's record", 'c2 replicas with a record',
               'c2 replicas with an xb1 baseline', 'replicas of two variants',
               'a variant and a c2 replica', 'neutrality runs of another deck',
               'neutrality runs of c2']


@needs_openmc
@pytest.mark.parametrize('case', AN_REFUSALS)
def test_eigen_analyze_refusals(salt_variants, tmp_path, monkeypatch, capsys, case):
    """T6: eigen analyze exits 2 with no gate record."""
    entries, neut, extra, baseline, why = _an_case(case, salt_variants, tmp_path, monkeypatch)
    _neut_specs(tmp_path, neut)
    exports = _variant_exports(tmp_path, entries)
    a = P3AT.Analyze(tmp_path, monkeypatch, exports=exports, baseline=baseline, extra=extra)
    assert a.rc == 2, case
    assert why in capsys.readouterr().err, case
    assert not (tmp_path / 'gates' / 'manifest.json').exists()


# ================================================================ 5. salt_baseline_values

def _sb_stub(mp, spec):
    mp.setattr(TM, '_load_eigen_run', lambda d: ({'openmc_binary': {}}, spec, {}, Path(d) /
                                                 'statepoint.250.h5', 's' * 64))


def _sb_spec(entry, **over):
    s = {'budget_name': 'salt-baseline', 'tally_set': 'baseline',
         'deck_variant': None if entry is None else dict(entry, budget_conforms=True)}
    s.update(over)
    return s


@needs_openmc
@pytest.mark.parametrize('case,why', [
    ('a run of c2', 'a run of deck c2'),
    ('the baseline of another variant', 'the salt-baseline of c2-sb'),
    ('the production budget', "budget 'production'"),
    ('the full tallies', "tallies 'full'"),
    ('not conforming', 'not the preregistered salt-baseline')])
def test_salt_baseline_values_refusals(salt_variants, tmp_path, monkeypatch, case, why):
    """T6, T7: the XB1 baseline of a variant is its own preregistered
    salt-baseline run only."""
    sa, sb = _entry(salt_variants, 'c2-sa'), _entry(salt_variants, 'c2-sb')
    spec = {'a run of c2': _sb_spec(None),
            'the baseline of another variant': _sb_spec(sb),
            'the production budget': _sb_spec(sa, budget_name='production'),
            'the full tallies': _sb_spec(sa, tally_set='full'),
            'not conforming': _sb_spec(sa)}[case]
    if case == 'not conforming':
        spec['deck_variant']['budget_conforms'] = False
    _sb_stub(monkeypatch, spec)
    with pytest.raises(ValueError, match=why):
        TM.salt_baseline_values(tmp_path, sa)


# ================================================================ 6. delayed columns

def _bank_with_variant(world, entry, name='vbanks', of_record=False):
    d, _ = P7T.write_bank_record(world.tmp / name, world.E, world.w, world.g)
    rec = json.loads((d / 'bank_energies.json').read_text())
    if entry is not None:
        rec['deck_variant'] = entry
        rec['of_record'] = of_record
    return d, write_json(d / 'bank_energies.json', rec)


def _dcgen(world, out, deck, bank, record=None, seed=801):
    bdir, bsha = bank
    rec = [] if record is None else ['--deck-record', str(record)]
    return TM.main(['delayed-columns', 'generate', '--budget', 'production', '--seed', str(seed),
                    '--banks', str(bdir), '--banks-sha256', bsha, '--deck', str(deck),
                    '--volumes', str(world.vol), '--out-dir', str(out), '--build', 'necluster',
                    *rec])


@needs_openmc
def test_dc_generate_of_a_variant(salt_variants, tmp_path, monkeypatch, capsys):
    """delayed-columns generate on a variant deck with its record and the
    variant's bank record: geometry and materials the variant's, spec
    deck_variant (conforming at seed 801), never of record (T4; the bank
    record here says of record, so the variant rule alone decides)."""
    world = P7T.World(tmp_path, monkeypatch)
    entry = _entry(salt_variants, 'c2-sp')
    deck = _deck(salt_variants, 'c2-sp')
    out = tmp_path / 'dc'
    assert _dcgen(world, out, deck, _bank_with_variant(world, entry, of_record=True),
                  _rec(salt_variants, 'c2-sp')) == 0, capsys.readouterr().err
    s = json.loads((out / TM.DC_SPEC_JSON).read_text())
    assert s['of_record'] is False and s['deck_variant']['variant'] == 'c2-sp'
    assert s['deck_variant']['budget_conforms'] is True
    for n in ('geometry.xml', 'materials.xml'):
        assert (out / n).read_bytes() == (deck / n).read_bytes()
    assert _dcgen(world, tmp_path / 'dc2', deck, _bank_with_variant(world, entry, 'vb2'),
                  _rec(salt_variants, 'c2-sp'), seed=803) == 0
    assert json.loads((tmp_path / 'dc2' / TM.DC_SPEC_JSON).read_text())['deck_variant'][
        'budget_conforms'] is False


def test_dc_generate_of_c2_has_no_variant(tmp_path, monkeypatch, capsys):
    """T5: c2's delayed-column spec carries no deck_variant key."""
    world = P7T.World(tmp_path, monkeypatch)
    out = tmp_path / 'dc'
    assert _dcgen(world, out, C2_DECK, world.bank) == 0, capsys.readouterr().err
    assert 'deck_variant' not in json.loads((out / TM.DC_SPEC_JSON).read_text())


@needs_openmc
@pytest.mark.parametrize('case', ['c2 banks with a variant deck', 'variant banks with c2',
                                  "another variant's banks", 'variant deck without its record'])
def test_dc_generate_refusals(salt_variants, tmp_path, monkeypatch, capsys, case):
    """T8, T1: the bank record and the deck are of one deck."""
    world = P7T.World(tmp_path, monkeypatch)
    sp, sa = _entry(salt_variants, 'c2-sp'), _entry(salt_variants, 'c2-sa')
    deck, rec = _deck(salt_variants, 'c2-sp'), _rec(salt_variants, 'c2-sp')
    args, why = {
        'c2 banks with a variant deck': (lambda: (deck, world.bank, rec),
                                         'the bank record is of the deck c2, the deck is c2-sp'),
        'variant banks with c2': (lambda: (C2_DECK, _bank_with_variant(world, sp), None),
                                  'the bank record is of the deck c2-sp, the deck is c2'),
        "another variant's banks": (lambda: (deck, _bank_with_variant(world, sa), rec),
                                    'of the deck c2-sa, the deck is c2-sp'),
        'variant deck without its record': (lambda: (deck, _bank_with_variant(world, sp), None),
                                            'is not the deck of record c2')}[case]
    args = args()
    out = tmp_path / 'dc'
    assert _dcgen(world, out, *args) == 2, case
    assert why in capsys.readouterr().err
    assert not out.exists()


def _variant_dcrun(salt_variants, world, v='c2-sb', name='seed801'):
    entry = _entry(salt_variants, v)

    def edit(s):
        s['deck_variant'] = entry
        s['of_record'] = True          # the variant rule alone must make the kernel not of record
        s['deck']['files'] = {n: {'sha256': h} for n, h in entry['deck_sha256'].items()}
    return P7T.DCRun(world, name=name, spec_edit=edit), entry


def _dcexport(r, *extra):
    return TM.main(['delayed-columns', 'export', '--run-dir', str(r.run), '--out-dir',
                    str(r.out), '--volumes', str(r.world.vol), *extra])


@needs_openmc
def test_dc_export_of_a_variant(salt_variants, tmp_path, monkeypatch, capsys):
    """T4: the variant kernel's manifest carries deck_variant, of_record
    false; without the record, or with another's, exit 2."""
    world = P7T.World(tmp_path, monkeypatch)
    r, entry = _variant_dcrun(salt_variants, world)
    assert _dcexport(r) == 2
    assert 'accepted only through its record' in capsys.readouterr().err
    assert _dcexport(r, '--deck-record', str(_rec(salt_variants, 'c2-sa'))) == 2
    assert 'is the record of c2-sa' in capsys.readouterr().err
    assert not (r.out / 'manifest.json').exists()
    assert _dcexport(r, '--deck-record', str(_rec(salt_variants, 'c2-sb'))) == 0, \
        capsys.readouterr().err
    m = json.loads((r.out / 'manifest.json').read_text())
    assert m['deck_variant'] == entry and m['of_record'] is False


@needs_openmc
def test_dc_export_of_c2_refuses_a_record(salt_variants, tmp_path, monkeypatch, capsys):
    world = P7T.World(tmp_path, monkeypatch)
    r = P7T.DCRun(world)
    assert _dcexport(r, '--deck-record', str(_rec(salt_variants, 'c2-sb'))) == 2
    assert 'this one is of deck c2' in capsys.readouterr().err
    assert _dcexport(r) == 0, capsys.readouterr().err
    assert 'deck_variant' not in json.loads((r.out / 'manifest.json').read_text())


@needs_openmc
@pytest.mark.parametrize('orig,rerun,record,ok', [
    (None, 'c2-sa', None, False), ('c2-sa', None, 'c2-sa', False),
    ('c2-sa', 'c2-sb', 'c2-sa', False), ('c2-sa', 'c2-sa', None, False),
    ('c2-sa', 'c2-sa', 'c2-sb', False), ('c2-sa', 'c2-sa', 'c2-sa', True)])
def test_dc_merge_needs_one_deck(salt_variants, tmp_path, monkeypatch, capsys, orig, rerun,
                                 record, ok):
    """T9: merge refuses an original and a rerun of two decks (all else
    equal), and a variant pair without its record or with another's; a pair
    of one variant with its record merges."""
    world = P7T.World(tmp_path, monkeypatch)
    mg = P7T.Merge(world)
    for k, v in ((P7T.Kernel(mg.o.out), orig), (P7T.Kernel(mg.r.out), rerun)):
        if v is not None:
            k.edit(lambda m, v=v: m.update(deck_variant=_entry(salt_variants, v)))
    argv = ['delayed-columns', 'merge', '--original', str(mg.o.out), '--rerun', str(mg.r.out),
            '--out-dir', str(mg.out), '--volumes', str(world.vol)]
    if record is not None:
        argv += ['--deck-record', str(_rec(salt_variants, record))]
    rc = TM.main(argv)
    err = capsys.readouterr().err
    assert rc == (0 if ok else 2), err
    if not ok:
        assert not (mg.out / 'manifest.json').exists()
        if orig != rerun:
            assert 'the rerun differs from the original in deck_variant' in err


def _eigen_spec_dir(tmp, name, entry, budget='production', seed=1):
    d = tmp / name
    d.mkdir(parents=True)
    s = {'kind': 'msre eigen run spec', 'phase': 'TFM-MSRE P2', 'budget_name': budget,
         'settings': {'seed': seed}}
    if entry is not None:
        s['deck_variant'] = entry
    write_json(d / TM.EIGEN_SPEC_JSON, s)
    sp = d / 'statepoint.150.h5'
    sp.write_bytes(b'stand-in')
    return sp


@needs_openmc
def test_variant_bank_spec(salt_variants, tmp_path):
    """delayed-columns banks of a variant: each statepoint lies in a
    production run directory of the same variant record and its seed."""
    vi = TM.load_deck_record(_rec(salt_variants, 'c2-sa'))
    sa, sb = _entry(salt_variants, 'c2-sa'), _entry(salt_variants, 'c2-sb')
    TM.variant_bank_spec(_eigen_spec_dir(tmp_path, 'ok', sa, seed=3), vi, 3)
    for name, entry, budget, seed, why in (
            ('c2', None, 'production', 3, 'is not of the variant record'),
            ('other', sb, 'production', 3, 'is not of the variant record'),
            ('pilot', sa, 'pilot', 3, "budget 'pilot'"),
            ('seed', sa, 'production', 4, 'the bank seed is 3')):
        with pytest.raises(ValueError, match=why):
            TM.variant_bank_spec(_eigen_spec_dir(tmp_path, name, entry, budget, seed), vi, 3)


# ================================================================ 7. salt record

def _salt_record(root, out):
    return TM.main(['salt', 'record', '--variants-root', str(root), '--out-dir', str(out)])


@needs_openmc
def test_salt_record(salt_variants, tmp_path, capsys):
    """salt record on the regenerated variants: exit 0, salt_record.json then
    manifest.json; SV1, the four variants' SV items and SV8 pass; materials
    11 and 32 differ from c2 in each; SF1's factor and s equal this
    module's (U of c0 over the pre-fix U = 1.55, s = (1 - 1.55 u)/(1 - u),
    the route within 1e-15 of c0); SF7's readings equal this module's
    arithmetic on the decks; the record and deck sha256 are the pins;
    reactors/ unchanged."""
    for v in SALT_VARIANTS:
        DK._variant(salt_variants, v)
    before = DK._snapshot()
    out = tmp_path / '00runs' / 'salt'
    assert _salt_record(salt_variants['root'], out) == 0, capsys.readouterr().err
    rec = json.loads((out / 'salt_record.json').read_text())
    man = json.loads((out / 'manifest.json').read_text())
    assert rec['pass'] is True and all(rec['verdicts'].values()) and len(rec['verdicts']) == 6
    assert man['pass'] is True
    assert rec['SV1']['c1']['equal_pins'] and rec['SV1']['c2']['equal_reactors_bytes']
    assert rec['SV8']['pass'] is True
    assert rec['record_sha256'] == DK.VARIANT_RECORD_SHA256
    for v in SALT_VARIANTS:
        assert rec['deck_sha256'][v]['materials.xml'] == DK.VARIANT_MATERIALS_SHA256[v]
        assert rec['variants'][v]['materials_differing_from_c2'] == [11, 32]
    sf1 = rec['SF1']
    a, _ = DK.own_coreforge_salt(DK.CF_COMPOSITION, 'pre')
    up = sum(a[u] for u in DK.U_NUC)
    assert abs(sf1['u_ratio_c0_over_prefix'] - 1.55) <= 1e-14
    assert abs(sf1['u_atom_fraction_prefix_default'] - up) <= 1e-15 * up
    assert abs(sf1['s_route'] - (1 - 1.55 * up) / (1 - up)) <= 1e-15
    assert abs(sf1['s_from_c0'] - DK.C0_S_CARD) <= 1e-14
    assert sf1['max_rel_dev_route_vs_c0'] <= 1e-15
    for k, r in sf1['non_u_ratio_c0_over_prefix'].items():
        assert abs(r - DK.C0_S_CARD) <= 1e-14, k
    sf7 = rec['SF7']
    for key, deck in (('S0 (c2)', C2_DECK), ('Sa (c2-sa)', _deck(salt_variants, 'c2-sa')),
                      ('Sc (c2-sc)', _deck(salt_variants, 'c2-sc'))):
        N = DK._salt_N(deck)
        r = sf7[key]
        assert abs(r['atom_density_per_b_cm'] - sum(N.values())) <= 1e-14 * sum(N.values())
        assert abs(r['mass_density_g_cm3'] - DK._mass_density(N)) <= 1e-13
        assert abs(r['f_over_stoichiometric'] - DK._f_over_stoich(N)) <= 1e-14
    assert abs(sf7['Sc/S0 U-235 number density ratio'] - 1.0) <= 1e-12
    assert DK._snapshot() == before


@needs_openmc
@pytest.mark.parametrize('case', ['out under reactors', 'out not empty', 'a tampered deck',
                                  'a variant missing'])
def test_salt_record_refusals(salt_variants, tmp_path, capsys, case):
    """salt record exits 2 with no record: an output directory under
    reactors/ or not empty, a variants root holding a deck that is not its
    record's, or missing a variant."""
    root = salt_variants['root']
    out = tmp_path / '00runs' / 'salt'
    if case == 'out under reactors':
        out = tmp_path / '00runs' / 'reactors' / 'salt'
    elif case == 'out not empty':
        out.mkdir(parents=True)
        (out / 'x.txt').write_text('x\n')
    elif case in ('a tampered deck', 'a variant missing'):
        root = tmp_path / 'root' / '00runs'
        shutil.copytree(salt_variants['root'], root)
        if case == 'a tampered deck':
            with open(root / 'decks' / 'c2-sb' / 'settings.xml', 'a') as f:
                f.write('<!-- x -->\n')
        else:
            shutil.rmtree(root / 'decks' / 'c2-sc')
    assert _salt_record(root, out) == 2, case
    capsys.readouterr()
    assert not (out / 'salt_record.json').exists() and not (out / 'manifest.json').exists()


# ================================================================ 8. test round 2
# REV-f5ad846-01 (banks from the command line), the c2 bank path (c2_bank_spec,
# 0b646b5) and REV-f5ad846-02 (the lost-particle boundary).

h5 = P7T.h5                                  # bank-reading fixture (h5py and the stand-in)


def _put_spec(sp: Path, entry, budget='production', seed=1, **over) -> None:
    s = {'kind': 'msre eigen run spec', 'phase': 'TFM-MSRE P2', 'budget_name': budget,
         'settings': {'seed': seed}}
    if entry is not None:
        s['deck_variant'] = entry
    s.update(over)
    write_json(sp.parent / TM.EIGEN_SPEC_JSON, s)


def _banks_run(bk, out, items=None, record=None):
    extra = [] if record is None else ['--deck-record', str(record)]
    return bk.run(out, items=items, extra=extra)


@needs_openmc
def test_banks_of_a_variant_from_the_command_line(salt_variants, h5, tmp_path, monkeypatch,
                                                  capsys):
    """delayed-columns banks --deck-record: five variant production banks, each
    beside its own spec of the variant record and seed, give a bank record
    carrying deck_variant and never of record; a statepoint of another
    variant, of a pilot budget, of another seed, or with no spec is refused
    (exit 2, no output directory)."""
    bk = P7T.Banks(tmp_path, monkeypatch)
    sa, sb = _entry(salt_variants, 'c2-sa'), _entry(salt_variants, 'c2-sb')
    rec = _rec(salt_variants, 'c2-sa')
    for s, p, _ in bk.items:
        _put_spec(p, sa, seed=s)
    out = tmp_path / 'ok'
    assert _banks_run(bk, out, record=rec) == 0, capsys.readouterr().err
    r = json.loads((out / 'bank_energies.json').read_text())
    assert r['deck_variant'] == TM._variant_entry(TM.load_deck_record(rec))
    assert r['deck_variant']['variant'] == 'c2-sa' and r['of_record'] is False
    capsys.readouterr()
    sp1 = bk.items[0][1]
    for name, entry, budget, seed in (('c2', None, 'production', 1),
                                      ('other', sb, 'production', 1),
                                      ('pilot', sa, 'pilot', 1), ('seed', sa, 'production', 2)):
        _put_spec(sp1, entry, budget, seed)
        out = tmp_path / ('bad-' + name)
        assert _banks_run(bk, out, record=rec) == 2, name
        assert not out.exists(), name
    (sp1.parent / TM.EIGEN_SPEC_JSON).unlink()
    out = tmp_path / 'bad-nospec'
    assert _banks_run(bk, out, record=rec) == 2 and not out.exists()


@needs_openmc
def test_banks_c2_path_refuses_a_variant_run(salt_variants, h5, tmp_path, monkeypatch, capsys):
    """c2_bank_spec on the c2 bank path (no --deck-record): a statepoint whose
    run directory holds a spec with deck_variant is refused before any
    output directory exists; so is one reached by a symlink from a plain
    directory (resolve) and one whose spec is not an eigen spec; a c2 spec
    (no deck_variant) and no spec at all are accepted; with the variant's
    record the same variant banks are accepted."""
    bk = P7T.Banks(tmp_path, monkeypatch)
    sa = _entry(salt_variants, 'c2-sa')
    err = lambda: capsys.readouterr().err      # noqa: E731
    sp1 = bk.items[0][1]
    # (a) a variant spec beside the statepoint
    _put_spec(sp1, sa)
    out = tmp_path / 'refused'
    assert bk.run(out) == 2
    assert not out.exists() and "salt variant 'c2-sa'" in err()
    # (b) a symlink from a plain directory to the variant run's statepoint
    plain = tmp_path / 'plain'
    plain.mkdir()
    link = plain / 'statepoint.150.h5'
    link.symlink_to(sp1)
    items = [(1, link, bk.items[0][2])] + bk.items[1:]
    out = tmp_path / 'refused-link'
    assert bk.run(out, items=items) == 2 and not out.exists()
    assert "salt variant 'c2-sa'" in err()
    # (c) a spec of another kind beside the statepoint is not skipped
    _put_spec(sp1, None, kind='x')
    out = tmp_path / 'refused-kind'
    assert bk.run(out) == 2 and not out.exists()
    # (d) a c2 spec (the key absent) and the key null are accepted
    for name, over in (('c2spec', {}), ('nullkey', {'deck_variant': None})):
        _put_spec(sp1, None, **over)
        out = tmp_path / name
        assert bk.run(out) == 0, err()
        assert 'deck_variant' not in json.loads((out / 'bank_energies.json').read_text())
    # (e) no spec beside any statepoint (the P3 records)
    (sp1.parent / TM.EIGEN_SPEC_JSON).unlink()
    assert bk.run(tmp_path / 'nospec') == 0, err()
    # (f) the same variant banks with the variant's record
    for s, p, _ in bk.items:
        _put_spec(p, sa, seed=s)
    assert _banks_run(bk, tmp_path / 'withrec', record=_rec(salt_variants, 'c2-sa')) == 0, err()


@needs_openmc
def test_banks_c2_path_refuses_a_variant_in_the_last_item_only(salt_variants, h5, tmp_path,
                                                               monkeypatch, capsys):
    """W4: the c2 bank path checks every --bank item, not only the first: a
    variant spec beside the last statepoint alone is refused (exit 2, no
    output directory), and with no spec anywhere the same banks are accepted."""
    bk = P7T.Banks(tmp_path, monkeypatch)
    sa = _entry(salt_variants, 'c2-sa')
    for _, p, _sha in bk.items[:-1]:
        assert not (p.parent / TM.EIGEN_SPEC_JSON).exists()
    _put_spec(bk.items[-1][1], sa)
    out = tmp_path / 'refused-last'
    assert bk.run(out) == 2
    assert not out.exists() and "salt variant 'c2-sa'" in capsys.readouterr().err
    (bk.items[-1][1].parent / TM.EIGEN_SPEC_JSON).unlink()
    assert bk.run(tmp_path / 'ok') == 0, capsys.readouterr().err


# the lost-particle check of the salt-baseline (card B4, stage 1) at its boundary

def _sb_world(tmp, mp, n_lost):
    import sys
    import types
    import numpy as np
    run = tmp / 'sbrun'
    run.mkdir()
    entry = dict(_entry_stub(), budget_conforms=True)
    budget = dict(SALT_BASELINE)
    spec = {'budget_name': 'salt-baseline', 'tally_set': 'baseline', 'deck_variant': entry,
            'build_name': 'necluster', 'expected_build': dict(TM.NAMED_BUILDS['necluster']),
            'budget': budget, 'settings': {'seed': 1}}
    write_json(run / TM.EIGEN_SPEC_JSON, spec)
    write_json(run / TM.EIGEN_RUN_JSON, {'site': 'necluster', 'site_label': 'x'})
    sp = run / 'statepoint.250.h5'
    import h5py
    with h5py.File(sp, 'w') as f:
        f.create_dataset('entropy', data=np.ones(250))
    mp.setattr(TM, '_load_eigen_run', lambda d: ({'openmc_binary': {}}, spec, {'site': 'necluster',
                                                 'site_label': 'x'}, sp, 's' * 64))
    mp.setattr(TM.C, 'binary_values', lambda b: dict(TM.NAMED_BUILDS['necluster']))
    mp.setattr(TM.C, 'statepoint_values', lambda p: {
        'k_combined': (1.0, 1e-4), 'beta_eff': 0.0065, 'lambda_eff_s': 3.2e-4,
        'ifp': {'ifp-denominator': 2.0}, 'definitions': {}})
    mp.setattr(TM, '_scan_log', lambda p: {'n_lost_lines': n_lost})

    class Tally:
        def get_values(self, scores=None, value='mean'):
            return np.array([2.0e-3 if value == 'mean' else 1.0e-5])

    class SP:
        def __init__(self, path):
            self.n_particles, self.n_batches = budget['particles'], budget['batches']
            self.n_inactive, self.seed, self.n_realizations = budget['inactive'], 1, 200
            self.global_tallies = [{'name': b'leakage', 'mean': 0.1, 'std_dev': 1e-3}]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get_tally(self, name=None):
            return Tally()
    mod = types.ModuleType('openmc')
    mod.StatePoint = SP
    mp.setitem(sys.modules, 'openmc', mod)
    return run, entry


def _entry_stub():
    return {'variant': 'c2-sa', 'record': {'sha256': 'a' * 64}}


@pytest.mark.parametrize('n_lost,ok', [(0, True), (1, False), (2, False)])
def test_salt_baseline_lost_particle_boundary(tmp_path, monkeypatch, n_lost, ok):
    """B4 stage 1: lost_particles_zero is exactly lost == 0: one lost-particle
    line in the log, or one particle_*.h5, fails it and the pass."""
    pytest.importorskip('h5py')
    run, entry = _sb_world(tmp_path, monkeypatch, n_lost)
    v = TM.salt_baseline_values(run, entry)
    assert v['lost_particles'] == n_lost
    assert v['checks']['lost_particles_zero'] is ok
    assert v['pass'] is False or ok
    if not ok:
        assert v['pass'] is False


def test_salt_baseline_particle_file_counts_as_lost(tmp_path, monkeypatch):
    pytest.importorskip('h5py')
    run, entry = _sb_world(tmp_path, monkeypatch, 0)
    (run / 'particle_1_2.h5').write_bytes(b'x')
    v = TM.salt_baseline_values(run, entry)
    assert v['lost_particles'] == 1 and v['checks']['lost_particles_zero'] is False
