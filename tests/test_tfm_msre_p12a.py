"""TASK-20261012-04 P12a (card addendum 2026-11-22, C3, D1-D6): deck c3 in
``tools/tfm_msre.py``.

Deck c3 = ``reactors/MSRE-OpenMC_c3/``, the five files of the P11a c2-sa
recipe byte for byte (Q70), is the deck of record from P12; c2 stays the
default (Q74). The generator side (``scripts/msre_deck_c1.py generate
--variant c3``) is in ``test_msre_deck_c1`` (its P12a section). Every
expected value below is this module's: the pins from the committed bytes
and the card's G3 prefixes, the Sa run inputs of P11b pinned by sha256
(read by the test author from ``00runs/msre-p11b-r1-c2-sa-{runs,pair}``),
and the c2 default-path digests computed by the test author with the master
tool (``git archive 294c0c4``, the base of the branch; card D3's SV7 method)
under the harness below.

What is checked:

1. Identity (D1, D2): ``DECK_PINS['c3']`` are the committed bytes, the c2-sa
   materials of P11a and the G3 prefixes; ``DECK_BLOBS['c3']`` the git blob
   ids of the committed files; ``DECK_COMMITS['c3']`` a commit whose tree
   holds the five blobs and that touches nothing else (git, when the tree is
   a repository). ``deck_of_record`` takes c3 only at its sha256 and only in
   ``reactors/MSRE-OpenMC_c3`` of the tree: the same bytes elsewhere (the
   P11a variant under ``00runs/``) and a c3 directory with any one file
   changed are refused; ``--deck-record`` with c3 is refused, while the same
   bytes under ``00runs/`` with the c2-sa record stay the P11a variant.
2. ``deck_label`` 'c3' and the ``deck_of_record`` entry on every c3
   artifact (eigen, baseline, delayed-column and time-kernel specs, run
   records, export manifests, bank records, the gate record, the compare
   record, the baseline record, the intake record) and on no c2 artifact.
3. D3: c2's default paths (eigen neutrality, production with both builds,
   baseline I6, delayed-columns production, time-kernels production) and the
   c2-sa variant path write the specs and run inputs of the master tool.
4. D4: ``eigen generate --deck reactors/MSRE-OpenMC_c3 --budget production
   --seed k --tallies full --build necluster`` writes the four OpenMC inputs
   of the Sa run of seed k (k = 1..5; tallies.xml with the openmc of the
   pins), the neutrality pair those of the Sa pair; the delayed-column inputs
   of c3 equal those of the c2-sa variant from the same bank arrays.
5. D5 refusals (exit 2) and the c3 rules of every subcommand (budgets,
   build, sites, banks, merges, compares, baseline kinds and caps).
6. The c3 gate record is of record only under c2's rule and every R1-R8
   condition (R2, R3, R4, refinement pass, XB1 evaluated and passing, R6
   evaluated), and msrnoise's reader accepts it without a warning.
7. D6: I3's salt check of c3 (only materials 11 and 32 differ from c2, at
   922.039 K), and c2's intake never goes through it (the shadowed-label
   defect the implementer fixed in ``i3_geometry``).

Needs: openmc (generate writes tallies.xml with it; I3 parses the deck) for
the tests so marked, h5py for the bank tests (the time-kernel source file).
The records under ``00runs/`` (the Sa runs, the intake of record, Sa's
salt-baseline readings) are read where present (this checkout or the main
worktree of a linked one) and those tests skip without them.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

import test_msre_deck_c1 as DK
import test_tfm_msre_p2 as P2T
import test_tfm_msre_p3a as P3AT
import test_tfm_msre_p7 as P7T
from msrnoise.tfm import validate as V

TM = P2T.TM                 # tools/tfm_msre.py as test_tfm_msre_p2 loads it (one instance)
ROOT = Path(__file__).resolve().parents[1]
C0_DECK = ROOT / 'reactors' / 'MSRE-OpenMC_c0'
C1_DECK = ROOT / 'reactors' / 'MSRE-OpenMC_c1'
C2_DECK = ROOT / 'reactors' / 'MSRE-OpenMC_c2'
C3_DECK = ROOT / 'reactors' / 'MSRE-OpenMC_c3'
DECK_FILES = ('geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml', 'plots.xml')
HAVE_OPENMC = importlib.util.find_spec('openmc') is not None
HAVE_H5PY = importlib.util.find_spec('h5py') is not None
needs_openmc = pytest.mark.skipif(not HAVE_OPENMC, reason='openmc is not importable (CI venv)')
needs_h5py = pytest.mark.skipif(not HAVE_H5PY, reason='h5py is not importable (CI venv)')
pytestmark = pytest.mark.filterwarnings('ignore:Another .* instance already exists with id')

write_json, sha256 = P2T.write_json, P2T.sha256
NB = dict(P3AT.NB)                     # the necluster build (three values)
OPENMC_OF_THE_PINS = '0.16.1.dev53+g1f95c65b9'   # tallies.xml is openmc's XML writer's

# card G3 (P11a c2-sa deck): the sha256 prefixes; the full values are the
# committed bytes, checked against c2's geometry, c0's settings, tallies and
# plots and P11a's c2-sa materials (test_msre_deck_c1)
G3_PREFIX = {'geometry.xml': 'da785618', 'materials.xml': '6113a3ca', 'plots.xml': '01bf0ff8',
             'settings.xml': '46244e33', 'tallies.xml': 'c5253ec8'}
C3_PINS = {'geometry.xml': DK.DECK_SHA256['c2']['geometry.xml'],
           'materials.xml': DK.VARIANT_MATERIALS_SHA256['c2-sa'],
           'settings.xml': DK.C0_SHA256['settings.xml'], 'tallies.xml': DK.C0_SHA256['tallies.xml'],
           'plots.xml': DK.C0_SHA256['plots.xml']}
SA_RECORD_SHA256 = DK.VARIANT_RECORD_SHA256['c2-sa']

# D4: the OpenMC inputs of the Sa runs of P11b (00runs/msre-p11b-r1-c2-sa-runs/seed<k>,
# -pair/{a,b}), read by the test author; geometry and materials are the c3 pins
SA_SETTINGS = {1: 'd953c5f69d1e69440dee9881debaa67db6e2cc55a64a627f3c4ffa9540e31673',
               2: '3c2b266a8871fbe2a015ab71d73c02497bce113ead8339b85bc2a07b46c737b9',
               3: 'c87692f5d0af97338a95f138288be697c1b6e21f72f323cede4226c94fa80e04',
               4: '387fbd60d74186cb08be3e2121b84a972dea0da7197feb82c1f50d82d3be57d4',
               5: '0e7036c9ad118abd2a92e140c8fca3761cee9e88d047b6971014f1b31d040d1c'}
SA_TALLIES_FULL = '7b4020f28e9acddff97ab0f24f5abd4fb3df68a1f783c88ce38eeab4696655fa'
SA_PAIR = {'a': ('067c2142987693b9f6daef2aa4d300b87a0c01d2a2dc065699d955c5441e1a04',
                 SA_TALLIES_FULL, 'full'),
           'b': ('067c2142987693b9f6daef2aa4d300b87a0c01d2a2dc065699d955c5441e1a04',
                 'ec018514eb4d24abf371a00ce17516770a4753b09d637d690c0e1ae2d2cf820b', 'ifp')}
# Sa's salt-baseline readings (card G2; C3_I5_PINS of the tool, the run record 19421da8)
SA_I5 = {'k': (1.023384, 0.000171), 'run_record_prefix': '19421da8'}


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    """The code under test runs git (tool records, the deck commit): no
    inherited GIT_* variable may reach it."""
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _git_blob(path: Path) -> str:
    data = Path(path).read_bytes()
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def _git(*args) -> str | None:
    try:
        p = subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True,
                           timeout=60, env=_clean_env())
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout if p.returncode == 0 else None


@lru_cache(maxsize=None)
def _deck_commit_here() -> bool:
    """True when ROOT is the top level of a git checkout that holds the deck
    commit (a copy of the tree nested in another checkout is not)."""
    top = _git('rev-parse', '--show-toplevel')
    if top is None or Path(top.strip()).resolve() != ROOT.resolve():
        return False
    return _git('rev-parse', '--verify', TM.DECK_COMMITS['c3'] + '^{commit}') is not None


@lru_cache(maxsize=None)
def _runs_root() -> Path | None:
    """00runs of this checkout, or of the main worktree of a linked one, that
    holds the Sa records (None without them)."""
    cands = [ROOT / '00runs']
    top = _git('rev-parse', '--show-toplevel')
    out = _git('rev-parse', '--git-common-dir')
    if out and top and Path(top.strip()).resolve() == ROOT.resolve():
        common = Path(out.strip())
        cands.append((common if common.is_absolute() else ROOT / common).resolve().parent
                     / '00runs')
    for c in cands:
        if (c / 'msre-p11b-r1-c2-sa-runs' / 'seed1' / 'settings.xml').is_file():
            return c
    return None


def _need_runs(*rel) -> Path:
    base = _runs_root()
    if base is None or not all((base / r).exists() for r in rel):
        pytest.skip(f'the records {rel} under 00runs/ are not here')
    return base


def _spec(d: Path, name=None) -> dict:
    return json.loads((d / (name or TM.EIGEN_SPEC_JSON)).read_text())


def _copy_deck(src: Path, dst: Path) -> Path:
    dst.mkdir(parents=True)
    for n in DECK_FILES:
        shutil.copyfile(src / n, dst / n)
    return dst


def _c3_files() -> dict:
    return {n: {'sha256': h} for n, h in C3_PINS.items()}


def _label_c3(obj: dict, files_key='deck') -> dict:
    """A synthetic artifact made c3's: deck_label 'c3' and c3's five sha256."""
    obj[TM.DECK_LABEL] = 'c3'
    if files_key == 'deck':
        obj.setdefault('deck', {})
        obj['deck']['files'] = _c3_files()
    elif files_key == 'manifest':
        obj['deck_files_sha256'] = dict(C3_PINS)
    return obj


# ---------------------------------------------------------------- fixtures

@pytest.fixture(scope='module')
def sa_variant(tmp_path_factory):
    """The P11a c2-sa variant (deck and record) regenerated under tmp/00runs/
    by the generator (its record's sha256 is the tool's pin)."""
    if not HAVE_OPENMC:
        pytest.skip('the generator needs the openmc Python package')
    base = tmp_path_factory.mktemp('p12a_sa') / '00runs'
    p = DK._generate_variant('c2-sa', base / 'decks' / 'c2-sa', base / 'records' / 'c2-sa')
    assert p.returncode == 0, p.stderr
    return {'deck': base / 'decks' / 'c2-sa',
            'record': base / 'records' / 'c2-sa' / TM.VARIANT_RECORD_JSON}


def _i5_readings(tmp: Path, mp, *, k=(1.0233840, 1.71e-4), lost=0, inactive=50, names=None,
                 **over) -> Path:
    """A stand-in for Sa's salt-baseline readings (`salt baseline` of P11b),
    the tool's C3_I5_PINS patched to it: the conforming salt-baseline of the
    c2-sa record on c3's bytes."""
    names = names or {'run_record_sha256': 'r' * 64, 'spec_sha256': 'p' * 64,
                      'statepoint_sha256': 's' * 64}
    d = tmp / 'i5_readings'
    d.mkdir(parents=True, exist_ok=True)
    r = {'kind': TM.KIND_SALT_BASELINE, 'variant': 'c2-sa',
         'deck_variant': {'variant': 'c2-sa', 'record': {'sha256': SA_RECORD_SHA256},
                          'deck_sha256': dict(C3_PINS), 'budget_conforms': True},
         'run_record_sha256': names['run_record_sha256'], 'spec_sha256': names['spec_sha256'],
         'statepoint': {'name': 'statepoint.250.h5', 'sha256': names['statepoint_sha256']},
         'k_combined': list(k), 'beta_eff': 0.006930, 'lambda_eff_s': 2.7512e-4,
         'ifp_sd_first_order': {'beta_eff': 4.7e-5, 'lambda_eff_s': 2.1e-7},
         'leakage': [0.038425, 1e-5], 'entropy': {'p3_inactive_batches': inactive},
         'lost_particles': lost, 'checks': {'lost_particles_zero': lost == 0}, 'pass': lost == 0,
         'build': {'name': 'necluster'}, 'site_label': 'necluster worker 2',
         'budget': {'particles': 200000, 'batches': 250, 'inactive': 50}}
    r.update(over)
    sha = write_json(d / TM.SALT_BASELINE_JSON, r)
    mp.setattr(TM, 'C3_I5_PINS', dict(names, readings_sha256=sha))
    return d


def _egen(out, deck, *args):
    return TM.main(['eigen', 'generate', '--deck', str(deck), '--out-dir', str(out), *args])


def _c3_prod(tmp, mp, out, seed=1, extra=(), budget='production', tallies='full'):
    """eigen generate of a c3 production run directory (the build record and
    volume record stubbed by test_tfm_msre_p2's harness, the I5 readings by
    _i5_readings)."""
    P2T._generate_harness(mp, tmp)
    r5 = _i5_readings(tmp, mp)
    return _egen(out, C3_DECK, '--budget', budget, '--seed', str(seed), '--tallies', tallies,
                 '--build', 'necluster', '--volumes', str(tmp / 'vol'), '--i5-readings',
                 str(r5), *extra)


# ================================================================ 1. identity (D1, D2)

def test_deck_pins_of_c3_are_the_committed_c2sa_bytes():
    """D1, D2, M3: DECK_PINS['c3'] equals the sha256 of the five committed
    files, which are c2's geometry, P11a's c2-sa materials and c0's
    settings, tallies and plots (G3 prefixes); c2's pins are unchanged and
    differ from c3's in materials.xml only; the generator's pins are the
    tool's."""
    assert sorted(p.name for p in C3_DECK.iterdir()) == sorted(DECK_FILES)
    got = {n: sha256(C3_DECK / n) for n in DECK_FILES}
    assert TM.DECK_PINS['c3'] == got == C3_PINS
    for n in DECK_FILES:
        assert got[n].startswith(G3_PREFIX[n]), n
    assert TM.DECK_PINS['c2'] == {n: sha256(C2_DECK / n) for n in DECK_FILES}
    assert [n for n in DECK_FILES if TM.DECK_PINS['c2'][n] != TM.DECK_PINS['c3'][n]] == [
        'materials.xml']
    gen = DK._load_generator()
    assert dict(gen.C3_SHA256) == C3_PINS and gen.C3_RECIPE_RECORD_SHA256 == SA_RECORD_SHA256
    assert TM.VARIANT_RECORD_PINS['c2-sa'] == SA_RECORD_SHA256


def test_deck_blobs_and_roles_of_c3():
    """D2: DECK_BLOBS['c3'] are the git blob ids of the committed files (as
    git hash-object computes them); the roles name c3 the deck of record from
    P12 and keep c2's role."""
    assert TM.DECK_BLOBS['c3'] == {n: _git_blob(C3_DECK / n) for n in DECK_FILES}
    assert 'P12' in TM.DECK_ROLES['c3'] and 'deck of record' in TM.DECK_ROLES['c3']
    assert TM.DECK_ROLES['c2'].startswith('the deck of record')
    assert TM.C3_DIR.resolve() == C3_DECK.resolve() and TM.C3_REL == 'reactors/MSRE-OpenMC_c3'
    assert TM.DECK_LABEL == 'deck_label'


# The deck commit whose tree holds, under reactors/MSRE-OpenMC_c3/, exactly the five blobs
# DECK_BLOBS['c3'] and which changes only those five paths (git ls-tree and git show
# --name-only of it, checked when this module was written; TASK-20261130-01 P5: the pinned
# commit id stands in for re-reading those immutable objects).
C3_DECK_COMMIT = '3bfd3d0d8a7337cffd03f45d8256677323d594a8'


def test_deck_commit_of_c3_is_the_pinned_commit():
    """D2: DECK_COMMITS['c3'] is the deck commit (the five blobs, committed alone, card C3)."""
    assert TM.DECK_COMMITS['c3'] == C3_DECK_COMMIT


def test_deck_of_record_recognizes_c2_and_c3():
    """deck_of_record: c2 at its pins (as before P12); c3 at its pins in
    reactors/MSRE-OpenMC_c3 with a c3 deck record that equals its pins."""
    lab, dr = TM.deck_of_record(C2_DECK)
    assert lab == 'c2' and dr['sha256_equal_pins'] is True
    lab, dr = TM.deck_of_record(C3_DECK)
    assert lab == 'c3' and dr['sha256_equal_pins'] is True
    assert {n: dr['files'][n]['sha256'] for n in DECK_FILES} == C3_PINS
    with pytest.raises(ValueError):
        TM.deck_of_record(C0_DECK)
    with pytest.raises(ValueError):
        TM.deck_of_record(C1_DECK)


@pytest.mark.parametrize('where', ['00runs/tfm_msre/p11a-r1-variants/decks/c2-sa', 'reactors-c3',
                                   'x/reactors/MSRE-OpenMC_c3'])
def test_c3_bytes_elsewhere_are_not_c3(tmp_path, where):
    """M1: the bytes of c3 outside reactors/MSRE-OpenMC_c3 of this tree (the
    P11a variant under 00runs/, any other directory, a directory of the same
    name in another tree) are not the deck of record: refused."""
    d = _copy_deck(C3_DECK, tmp_path / where)
    with pytest.raises(ValueError, match='holds the bytes of deck c3 outside'):
        TM.deck_of_record(d)


@pytest.mark.parametrize('name', DECK_FILES)
def test_c3_with_one_file_changed_is_refused(tmp_path, monkeypatch, name):
    """M2, D5 (a modified c3 file): with C3_DIR pointed at a copy of c3 and
    one byte appended to one of its five files, deck_of_record refuses it
    (neither c2 nor c3), and so does eigen generate (exit 2, no run
    directory)."""
    d = _copy_deck(C3_DECK, tmp_path / 'reactors' / 'MSRE-OpenMC_c3')
    monkeypatch.setattr(TM, 'C3_DIR', d)
    assert TM.deck_of_record(d)[0] == 'c3'           # the unmodified copy is c3 at C3_DIR
    with open(d / name, 'ab') as f:
        f.write(b'\n')
    with pytest.raises(ValueError, match='nor the deck of record c3'):
        TM.deck_of_record(d)
    out = tmp_path / 'run'
    assert _egen(out, d, '--budget', 'neutrality', '--seed', '1', '--tallies', 'ifp',
                 '--build', 'necluster') == 2
    assert not out.exists()


@needs_openmc
def test_deck_record_with_c3_is_refused_and_the_variant_stays(sa_variant, tmp_path, capsys):
    """M4, D5: load_deck_record refuses reactors/MSRE-OpenMC_c3 with the
    c2-sa record (c3 is no salt variant); eigen generate --deck-record with
    c3 exits 2; the same bytes under 00runs/ with that record stay the P11a
    variant (deck_variant c2-sa, no deck_label, not of record)."""
    with pytest.raises(ValueError, match='is not a salt variant'):
        TM.load_deck_record(sa_variant['record'], C3_DECK)
    args = ('--budget', 'neutrality', '--seed', '1', '--tallies', 'ifp', '--build', 'necluster')
    out = tmp_path / 'c3rec'
    assert _egen(out, C3_DECK, *args, '--deck-record', str(sa_variant['record'])) == 2
    assert 'is not a salt variant' in capsys.readouterr().err and not out.exists()
    for n in DECK_FILES:
        assert (sa_variant['deck'] / n).read_bytes() == (C3_DECK / n).read_bytes(), n
    out = tmp_path / 'sa'
    assert _egen(out, sa_variant['deck'], *args, '--deck-record',
                 str(sa_variant['record'])) == 0, capsys.readouterr().err
    s = _spec(out)
    assert s['deck_variant']['variant'] == 'c2-sa' and s['of_record'] is False
    assert TM.DECK_LABEL not in s and 'deck_of_record' not in s
    out = tmp_path / 'norec'
    assert _egen(out, sa_variant['deck'], *args) == 2
    assert 'is not the deck of record c2' in capsys.readouterr().err


def test_artifact_deck_rules():
    """artifact_deck: no label is c2 (every P1-P11 artifact); label c3 with
    c3's files (or none) is c3; a label other than c3, a c3 label beside
    other files, c3's files without a label, and a variant with a label are
    refused; the variant's id otherwise."""
    assert TM.artifact_deck({}) == 'c2'
    assert TM.artifact_deck({}, {n: {'sha256': h} for n, h in TM.DECK_PINS['c2'].items()}) == 'c2'
    assert TM.artifact_deck({'deck_label': 'c3'}) == 'c3'
    assert TM.artifact_deck({'deck_label': 'c3'}, _c3_files()) == 'c3'
    assert TM.artifact_deck({'deck_label': 'c3'}, dict(C3_PINS)) == 'c3'
    assert TM.artifact_deck({'deck_variant': {'variant': 'c2-sa'}}, _c3_files()) == 'c2-sa'
    for obj, files in (({'deck_label': 'c2'}, None),
                       ({'deck_label': 'c3'}, {n: {'sha256': h}
                                               for n, h in TM.DECK_PINS['c2'].items()}),
                       ({}, _c3_files()),
                       ({'deck_variant': {'variant': 'c2-sa'}, 'deck_label': 'c3'}, None)):
        with pytest.raises(ValueError):
            TM.artifact_deck(obj, files)
    assert TM.spec_deck(_label_c3({})) == 'c3'
    assert TM.manifest_deck(_label_c3({}, 'manifest')) == 'c3'
    assert TM.manifest_deck({'deck_files_sha256': dict(TM.DECK_PINS['c2'])}) == 'c2'


def test_c3_spec_entry():
    """The keys every c3 artifact carries: deck_label 'c3' and the
    deck_of_record entry (deck, path, role, the five pins, the deck commit)."""
    e = TM.c3_spec_entry()
    assert e['deck_label'] == 'c3'
    d = e['deck_of_record']
    assert (d['deck'], d['path'], d['sha256'], d['commit']) == (
        'c3', 'reactors/MSRE-OpenMC_c3', C3_PINS, TM.DECK_COMMITS['c3'])
    assert d['role'] == TM.DECK_ROLES['c3']


# ================================================================ 2. eigen generate on c3

C3_GEN_CASES = {     # (budget, seed, tallies): of record (c2's rule per budget, deck c3)
    ('production', 1, 'full'): True, ('production', 5, 'full'): True,
    ('production', 6, 'full'): False, ('production', 1, 'ifp'): False,
    ('neutrality', 1, 'ifp'): True, ('neutrality', 1, 'full'): True,
    ('neutrality', 2, 'ifp'): False,
    ('production-h', 20, 'full-bt'): True, ('production-h', 21, 'full-bt'): False,
    ('production-h', 1, 'full'): False}


@needs_openmc
@pytest.mark.parametrize('case', list(C3_GEN_CASES), ids=lambda c: '-'.join(map(str, c)))
def test_eigen_generate_c3_spec(tmp_path, monkeypatch, capsys, case):
    """eigen generate --deck reactors/MSRE-OpenMC_c3: geometry and materials
    c3's bytes; the spec carries deck_label 'c3' and the deck_of_record
    entry, the deck's files at c3's pins, settings from c3's settings.xml;
    of record by c2's rule per budget (seeds, tallies, the necluster build)
    with deck c3 (M5, M7); production and production-h take I5 (iii) from
    c3's I5 readings (Q66)."""
    budget, seed, tallies = case
    out = tmp_path / 'run'
    assert _c3_prod(tmp_path, monkeypatch, out, seed=seed, budget=budget,
                    tallies=tallies) == 0, capsys.readouterr().err
    s = _spec(out)
    for n in ('geometry.xml', 'materials.xml'):
        assert (out / n).read_bytes() == (C3_DECK / n).read_bytes(), n
    assert s[TM.DECK_LABEL] == 'c3' and s['deck_of_record'] == TM.c3_spec_entry()['deck_of_record']
    assert {n: f['sha256'] for n, f in s['deck']['files'].items()} == C3_PINS
    assert s['settings']['source'] == "the deck's (settings.xml of deck c3)"
    assert 'deck_variant' not in s
    assert s['of_record'] is C3_GEN_CASES[case]
    assert s['build_name'] == 'necluster' and TM.spec_deck(s) == 'c3'
    if budget in ('production', 'production-h'):
        b = s['baseline_record']
        assert b['deck'] == 'c3' and b['I5_iii_P3_inactive'] == 50
        assert b['sha256'] == TM.C3_I5_PINS['readings_sha256']


def _c3_gen_case(case, tmp, mp):
    """(deck, extra args, message) of an eigen generate refusal."""
    P2T._generate_harness(mp, tmp)
    r5 = str(_i5_readings(tmp, mp))
    vol = ('--volumes', str(tmp / 'vol'))
    nb = ('--build', 'necluster')
    if case == 'pilot budget':
        return C3_DECK, ('--budget', 'pilot', '--seed', '901', *nb, *vol), 'deck c3 takes the budgets'
    if case == 'salt-baseline budget':
        return C3_DECK, ('--budget', 'salt-baseline', '--seed', '1', '--tallies', 'baseline',
                         *nb), 'deck c3 takes the budgets'
    if case == 'the p7b2 build':
        return C3_DECK, ('--budget', 'neutrality', '--seed', '1', '--tallies', 'ifp', '--build',
                         'p7b2', '--build-record', str(tmp / 'br.json')), 'runs on the build'
    if case == "c2's P1 baseline record":
        bl = P2T._generate_harness(mp, tmp, baseline_inactive=50)
        return C3_DECK, ('--budget', 'production', '--seed', '1', *nb, *vol, '--baseline-record',
                         str(bl), '--i5-readings', r5), "deck c3's I5 is --i5-readings"
    if case == 'I5 readings not the pin':
        p = Path(r5) / TM.SALT_BASELINE_JSON
        p.write_text(p.read_text() + ' ')
        return C3_DECK, ('--budget', 'production', '--seed', '1', *nb, *vol, '--i5-readings',
                         r5), 'is not the I5 of deck c3'
    if case == 'I5 readings of another deck':
        r = _i5_readings(tmp / 'x', mp, deck_variant={'variant': 'c2-sa', 'record': {
            'sha256': SA_RECORD_SHA256}, 'deck_sha256': dict(TM.DECK_PINS['c2']),
            'budget_conforms': True})
        return C3_DECK, ('--budget', 'production', '--seed', '1', *nb, *vol, '--i5-readings',
                         str(r)), 'on the bytes of deck c3'
    if case == 'I5 readings naming another run':
        r = _i5_readings(tmp / 'x', mp, run_record_sha256='q' * 64)
        return C3_DECK, ('--budget', 'production', '--seed', '1', *nb, *vol, '--i5-readings',
                         str(r)), 'not the pins'
    if case == 'I5 inactive batches not 50':
        r = _i5_readings(tmp / 'x', mp, inactive=40)
        return C3_DECK, ('--budget', 'production', '--seed', '1', *nb, *vol, '--i5-readings',
                         str(r)), 'inactive batches'
    if case == 'c2 deck with --i5-readings':
        return C2_DECK, ('--budget', 'neutrality', '--seed', '1', '--tallies', 'ifp', *nb,
                         '--i5-readings', r5), 'is the I5 of deck c3'
    raise AssertionError(case)


C3_GEN_REFUSALS = ['pilot budget', 'salt-baseline budget', 'the p7b2 build',
                   "c2's P1 baseline record", 'I5 readings not the pin',
                   'I5 readings of another deck', 'I5 readings naming another run',
                   'I5 inactive batches not 50', 'c2 deck with --i5-readings']


@pytest.mark.parametrize('case', C3_GEN_REFUSALS)
def test_eigen_generate_c3_refusals(tmp_path, monkeypatch, capsys, case):
    """M6, M7, D5: deck c3 takes the production, neutrality and production-h
    budgets only, on the necluster build only, and its I5 only as Sa's
    salt-baseline readings at the pin (on c3's bytes, naming the pinned run,
    I5 (iii) = 50 inactive batches); c2 takes no --i5-readings. Exit 2, no
    run directory."""
    deck, extra, why = _c3_gen_case(case, tmp_path, monkeypatch)
    capsys.readouterr()
    out = tmp_path / 'run'
    assert _egen(out, deck, *extra) == 2, case
    assert why in capsys.readouterr().err, case
    assert not out.exists()


# ---------------------------------------------------------------- D4: the Sa run inputs

@needs_openmc
@pytest.mark.parametrize('seed', [1, 2, 3, 4, 5])
def test_d4_c3_production_inputs_are_the_sa_inputs(tmp_path, monkeypatch, capsys, seed):
    """D4: the c3 production run directory of seed k writes the four OpenMC
    inputs of P11b's Sa run of seed k (pinned here; tallies.xml with the
    openmc of the pins), and its spec pins them."""
    import openmc
    out = tmp_path / f'seed{seed}'
    assert _c3_prod(tmp_path, monkeypatch, out, seed=seed) == 0, capsys.readouterr().err
    want = {'geometry.xml': C3_PINS['geometry.xml'], 'materials.xml': C3_PINS['materials.xml'],
            'settings.xml': SA_SETTINGS[seed], 'tallies.xml': SA_TALLIES_FULL}
    s = _spec(out)
    for n, h in want.items():
        if n == 'tallies.xml' and openmc.__version__ != OPENMC_OF_THE_PINS:
            continue
        assert sha256(out / n) == h == s['inputs_sha256'][n], n


@needs_openmc
@pytest.mark.parametrize('run', ['a', 'b'])
def test_d4_c3_neutrality_pair_inputs_are_the_sa_pair(tmp_path, monkeypatch, capsys, run):
    """D4: the c3 neutrality pair (seed 1; (a) full, (b) ifp) writes the
    inputs of the Sa pair of P11b."""
    import openmc
    settings, tallies, tset = SA_PAIR[run]
    out = tmp_path / run
    assert _c3_prod(tmp_path, monkeypatch, out, seed=1, budget='neutrality',
                    tallies=tset) == 0, capsys.readouterr().err
    assert sha256(out / 'settings.xml') == settings
    assert sha256(out / 'geometry.xml') == C3_PINS['geometry.xml']
    assert sha256(out / 'materials.xml') == C3_PINS['materials.xml']
    if openmc.__version__ == OPENMC_OF_THE_PINS:
        assert sha256(out / 'tallies.xml') == tallies


@needs_openmc
def test_d4_against_the_sa_run_directories(tmp_path, monkeypatch, capsys):
    """D4 on the records (skips without them): the c3 inputs of seeds 1-5
    and of the pair equal the Sa run directories' files byte for byte, and
    those still carry the hashes pinned in this module."""
    import openmc
    base = _need_runs('msre-p11b-r1-c2-sa-runs/seed5/settings.xml',
                      'msre-p11b-r1-c2-sa-pair/b/settings.xml')
    names = ['geometry.xml', 'materials.xml', 'settings.xml']
    if openmc.__version__ == OPENMC_OF_THE_PINS:
        names.append('tallies.xml')
    for seed in (1, 2, 3, 4, 5):
        sa = base / 'msre-p11b-r1-c2-sa-runs' / f'seed{seed}'
        assert sha256(sa / 'settings.xml') == SA_SETTINGS[seed]
        out = tmp_path / f's{seed}'
        assert _c3_prod(tmp_path / f't{seed}', monkeypatch, out, seed=seed) == 0
        for n in names:
            assert (out / n).read_bytes() == (sa / n).read_bytes(), (seed, n)
    for run, (_, _, tset) in SA_PAIR.items():
        sa = base / 'msre-p11b-r1-c2-sa-pair' / run
        out = tmp_path / f'p{run}'
        assert _c3_prod(tmp_path / f'tp{run}', monkeypatch, out, seed=1, budget='neutrality',
                        tallies=tset) == 0
        for n in names:
            assert (out / n).read_bytes() == (sa / n).read_bytes(), (run, n)
    capsys.readouterr()


def test_c3_i5_readings_of_record():
    """Q66 on the record (skips without it): Sa's salt-baseline readings are
    at the tool's pin, the conforming c2-sa salt-baseline on c3's bytes,
    naming the run record 19421da8..., k = 1.023384 +- 0.000171 (card G2),
    50 inactive batches by I5 (iii), no lost particle."""
    base = _need_runs('msre-p11b-r1-c2-sa-checks/salt_baseline/salt_baseline.json')
    r = TM.c3_i5_readings(base / 'msre-p11b-r1-c2-sa-checks' / 'salt_baseline')
    assert r['run_record_sha256'].startswith(SA_I5['run_record_prefix'])
    assert round(r['k_combined'][0], 6) == SA_I5['k'][0]
    assert round(r['k_combined'][1], 6) == SA_I5['k'][1]
    assert r['entropy']['p3_inactive_batches'] == 50 and r['lost_particles'] == 0


# ================================================================ 3. D3: c2's default paths

import test_tfm_msre_p10a as P10AT                                   # noqa: E402

D3_DROP = ('generated', 'host', 'tool', 'path', 'deck_dir', 'run_dir', 'written')


def _norm(obj, tmp: str):
    """A spec without its volatile keys (card D3: generated, host and tool
    fields aside; every path key, and any string under tmp, since the run
    directories are tmp's)."""
    if isinstance(obj, dict):
        return {k: _norm(v, tmp) for k, v in obj.items() if k not in D3_DROP}
    if isinstance(obj, list):
        return [_norm(v, tmp) for v in obj]
    if isinstance(obj, str) and tmp in obj:
        return '<tmp>'
    return obj


def _digest(spec: dict, tmp) -> str:
    s = _norm({k: v for k, v in spec.items() if k != 'inputs_sha256'}, str(Path(tmp).resolve()))
    return hashlib.sha256(json.dumps(s, sort_keys=True, separators=(',', ':')).encode()
                          ).hexdigest()


def c2_default_artifacts(tmp: Path, sa_record=None, sa_deck=None) -> dict:
    """{name: (normalized spec digest, inputs_sha256, spec keys)} of c2's
    default paths under this module's harness (each in its own monkeypatch
    context): eigen generate neutrality (necluster) and production (necluster;
    p7b2 with the stub build record), baseline generate i6, delayed-columns
    generate production 801, time-kernels generate production 901, and (with
    the c2-sa record) the variant's neutrality run. The test author ran this
    function with the master tool (git archive 294c0c4) to pin D3_PINS."""
    out = {}

    def take(name, d, spec_name):
        s = json.loads((d / spec_name).read_text())
        out[name] = (_digest(s, tmp), dict(s['inputs_sha256']), sorted(s))
    with pytest.MonkeyPatch.context() as mp:
        t = tmp / 'neut'
        P2T._generate_harness(mp, t)
        assert _egen(t / 'run', C2_DECK, '--budget', 'neutrality', '--seed', '1', '--tallies',
                     'ifp', '--build', 'necluster') == 0
        take('eigen neutrality', t / 'run', TM.EIGEN_SPEC_JSON)
    for build in ('necluster', 'p7b2'):
        with pytest.MonkeyPatch.context() as mp:
            t = tmp / f'prod-{build}'
            t.mkdir(parents=True)
            bl = P2T._generate_harness(mp, t, baseline_inactive=50)
            br = [] if build == 'necluster' else ['--build-record', str(t / 'br.json')]
            assert _egen(t / 'run', C2_DECK, '--budget', 'production', '--seed', '1',
                         '--build', build, *br, '--baseline-record', str(bl), '--volumes',
                         str(t / 'vol')) == 0
            take(f'eigen production {build}', t / 'run', TM.EIGEN_SPEC_JSON)
    with pytest.MonkeyPatch.context() as mp:
        t = tmp / 'i6'
        mp.setattr(TM.C, 'build_record_pins', lambda p: dict(
            {'executable_sha256': 'e' * 64, 'libopenmc_sha256': 'l' * 64,
             'commit_hash_printed': 'c' * 40}, build_record={'path': str(p), 'sha256': 'b' * 64}))
        assert TM.main(['baseline', 'generate', '--kind', 'i6', '--deck', str(C2_DECK),
                        '--out-dir', str(t / 'run')]) == 0
        take('baseline i6', t / 'run', TM.SPEC_JSON)
    with pytest.MonkeyPatch.context() as mp:
        t = tmp / 'dc'
        t.mkdir(parents=True)
        w = P7T.World(t, mp)
        bdir, bsha = w.bank
        assert TM.main(['delayed-columns', 'generate', '--budget', 'production', '--seed', '801',
                        '--banks', str(bdir), '--banks-sha256', bsha, '--deck', str(C2_DECK),
                        '--volumes', str(w.vol), '--out-dir', str(t / 'run'), '--build',
                        'necluster']) == 0
        take('delayed-columns production', t / 'run', TM.DC_SPEC_JSON)
    if HAVE_H5PY:
        with pytest.MonkeyPatch.context() as mp:
            t = tmp / 'tk'
            t.mkdir(parents=True)
            w = P10AT.World(t, mp)
            assert P10AT.gen(w, t / 'run', budget='production', seed=901) == 0
            take('time-kernels production', t / 'run', TM.TK_SPEC_JSON)
    if sa_record is not None:
        with pytest.MonkeyPatch.context() as mp:
            t = tmp / 'sa'
            P2T._generate_harness(mp, t)
            assert TM.main(['eigen', 'generate', '--deck', str(sa_deck), '--deck-record',
                            str(sa_record), '--out-dir', str(t / 'run'), '--budget',
                            'neutrality', '--seed', '1', '--tallies', 'ifp', '--build',
                            'necluster']) == 0
            take('c2-sa neutrality', t / 'run', TM.EIGEN_SPEC_JSON)
    return out


D3_PINS = {   # master 294c0c4 (git archive), this module's harness; test author 2026-11-23
    'baseline i6':
        '88a4da4cca7c2a4ac84e29e7abf670c65046d055efd97ca30a3faa9ccb145f37',
    'c2-sa neutrality':
        '030ef8aed61df54fee0631e3a13d5c335e900b9f6cb65fcb4ff37c4b81f3fd10',
    'delayed-columns production':
        '3428564d9274b525c556a62201c1ee494b278bc0092d6d8aead5ac1e55878d0b',
    'eigen neutrality':
        '37a13b7bdc924aa5beab1cf4cde46b74675b6e5c156931ec5193c7757b1aa57c',
    'eigen production necluster':
        'a00c66275c93f7e93a548ddb1fb5962fb9f21d6326207b0980378c04f14e96bd',
    'eigen production p7b2':
        'd4566f7f3ea0c727bdec57876057e4adf97bba8407d9b0cc301b47fe0196fbcd',
    'time-kernels production':
        '7f3ffa97009f8816767ee09652bf73eb41f5f1d5841bfdc844fb283d94fe7c97',
}
D3_INPUTS = {
    'baseline i6': {
        'geometry.xml': 'da7856185cd9fed09bae01501087630d6ef19a74f8fed99adfc76a39ec80cefe',
        'materials.xml': 'fcd663ab63b985a2e07de040b4392cf3d27fc9d4cc5f2dac0722fd7d1f2d9518',
        'settings.xml': '918875596a4a04c93025438a5bf1dfb61a8e037b5c4610eff976d2eed258ec96',
        'tallies.xml': 'c1b43c35541dc985278b0c32ae449145a151562c81f764681a1db99468318e9d',
    },
    'c2-sa neutrality': {
        'geometry.xml': 'da7856185cd9fed09bae01501087630d6ef19a74f8fed99adfc76a39ec80cefe',
        'materials.xml': '6113a3ca96d0b05136e10607058063f4aa83614bec8048435f61916784207bfa',
        'settings.xml': '067c2142987693b9f6daef2aa4d300b87a0c01d2a2dc065699d955c5441e1a04',
        'tallies.xml': 'ec018514eb4d24abf371a00ce17516770a4753b09d637d690c0e1ae2d2cf820b',
    },
    'delayed-columns production': {
        'geometry.xml': 'da7856185cd9fed09bae01501087630d6ef19a74f8fed99adfc76a39ec80cefe',
        'materials.xml': 'fcd663ab63b985a2e07de040b4392cf3d27fc9d4cc5f2dac0722fd7d1f2d9518',
        'settings.xml': 'efa0fe30dc7f4a938d14301738079ac6123cc6db59f8eaa30e50f9758a15a9f5',
        'tallies.xml': '9d9fdd0ef56721e239fb4183d2dd9fc0b261064db7cb6e4111cad4e175818aae',
    },
    'eigen neutrality': {
        'geometry.xml': 'da7856185cd9fed09bae01501087630d6ef19a74f8fed99adfc76a39ec80cefe',
        'materials.xml': 'fcd663ab63b985a2e07de040b4392cf3d27fc9d4cc5f2dac0722fd7d1f2d9518',
        'settings.xml': '067c2142987693b9f6daef2aa4d300b87a0c01d2a2dc065699d955c5441e1a04',
        'tallies.xml': 'ec018514eb4d24abf371a00ce17516770a4753b09d637d690c0e1ae2d2cf820b',
    },
    'eigen production necluster': {
        'geometry.xml': 'da7856185cd9fed09bae01501087630d6ef19a74f8fed99adfc76a39ec80cefe',
        'materials.xml': 'fcd663ab63b985a2e07de040b4392cf3d27fc9d4cc5f2dac0722fd7d1f2d9518',
        'settings.xml': 'd953c5f69d1e69440dee9881debaa67db6e2cc55a64a627f3c4ffa9540e31673',
        'tallies.xml': '7b4020f28e9acddff97ab0f24f5abd4fb3df68a1f783c88ce38eeab4696655fa',
    },
    'eigen production p7b2': {
        'geometry.xml': 'da7856185cd9fed09bae01501087630d6ef19a74f8fed99adfc76a39ec80cefe',
        'materials.xml': 'fcd663ab63b985a2e07de040b4392cf3d27fc9d4cc5f2dac0722fd7d1f2d9518',
        'settings.xml': 'd953c5f69d1e69440dee9881debaa67db6e2cc55a64a627f3c4ffa9540e31673',
        'tallies.xml': '7b4020f28e9acddff97ab0f24f5abd4fb3df68a1f783c88ce38eeab4696655fa',
    },
    'time-kernels production': {
        'geometry.xml': 'da7856185cd9fed09bae01501087630d6ef19a74f8fed99adfc76a39ec80cefe',
        'materials.xml': 'fcd663ab63b985a2e07de040b4392cf3d27fc9d4cc5f2dac0722fd7d1f2d9518',
        'settings.xml': '240da2cbb4ecce03842cf24ca583e050d534fd8da437db7722ea031a641795c3',
        'source.h5': '495450a8e567c1a6758f4c85f2226c9aee1654f19813674894991ee1cfdb4232',
        'tallies.xml': '7774ea94ee1ae2917eb1e59355f2cdaa0c1fe35e64a3fe31967d779a4fc627c5',
    },
}


@needs_openmc
def test_d3_c2_default_paths_write_what_master_wrote(sa_variant, tmp_path, capsys):
    """D3, M5: c2's default-path specs (eigen neutrality, production on both
    builds, baseline I6, delayed-columns and time-kernels production) and the
    c2-sa variant spec equal the master tool's (normalized digests and run
    inputs pinned from git archive 294c0c4; tallies.xml with the openmc of
    the pins), with no deck_label or deck_of_record key."""
    import openmc
    got = c2_default_artifacts(tmp_path, sa_variant['record'], sa_variant['deck'])
    capsys.readouterr()
    want = set(D3_PINS) - (set() if HAVE_H5PY else {'time-kernels production'})
    assert set(got) == want
    for name, (dig, inputs, keys) in got.items():
        assert TM.DECK_LABEL not in keys and 'deck_of_record' not in keys, name
        assert dig == D3_PINS[name], name
        for n, h in D3_INPUTS[name].items():
            if n == 'tallies.xml' and openmc.__version__ != OPENMC_OF_THE_PINS:
                continue
            assert inputs[n] == h, (name, n)


# ================================================================ 4. eigen run, export, analyze

def _c3_spec_dir(mp, budget_name='production'):
    """test_tfm_msre_p3a's run directory with its spec made c3's."""
    orig = P3AT._spec_dir

    def spec_dir(d, **kw):
        out = orig(d, **kw)
        s = json.loads((out / TM.EIGEN_SPEC_JSON).read_text())
        _label_c3(s)
        s['budget_name'] = budget_name
        write_json(out / TM.EIGEN_SPEC_JSON, s)
        return out
    mp.setattr(P3AT, '_spec_dir', spec_dir)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    return P3AT.Fake(tmp_path, monkeypatch)


def test_eigen_run_of_c3_on_necluster_carries_the_label(tmp_path, monkeypatch, capsys, fake):
    """eigen run (OpenMC stubbed) of a c3 spec at --site necluster runs and its
    run record carries deck_label 'c3'; a c2 spec's record has no label."""
    _c3_spec_dir(monkeypatch)
    r = P3AT.Run(tmp_path, monkeypatch, fake)
    assert r.rc == 0, capsys.readouterr().err
    assert r.rec[TM.DECK_LABEL] == 'c3' and r.calls['run'] == 1
    monkeypatch.undo()
    r2 = P3AT.Run(tmp_path / 'c2', monkeypatch, P3AT.Fake(tmp_path / 'c2', monkeypatch))
    assert r2.rc == 0, capsys.readouterr().err
    assert TM.DECK_LABEL not in r2.rec


@pytest.mark.parametrize('budget', ['production', 'neutrality', 'production-h'])
def test_eigen_run_of_c3_on_tnas_is_refused(tmp_path, monkeypatch, capsys, fake, budget):
    """M8, D5: a c3 production, neutrality or paper-H run at --site tnas is
    refused before anything runs (exit 2, no run record); the same spec
    without the label (c2) runs there (its control)."""
    _c3_spec_dir(monkeypatch, budget)
    r = P3AT.Run(tmp_path, monkeypatch, fake, site='tnas', worker=None, env=None)
    err = capsys.readouterr().err
    assert r.rc == 2 and r.calls['run'] == 0 and r.rec is None, err
    assert ('runs at --site necluster only' in err) or (budget == 'production-h'
                                                        and 'runs at the site(s)' in err), err
    if budget != 'production-h':
        monkeypatch.undo()
        t = tmp_path / 'c2'
        orig = P3AT._spec_dir

        def spec_dir(d, **kw):
            out = orig(d, **kw)
            s = json.loads((out / TM.EIGEN_SPEC_JSON).read_text())
            s['budget_name'] = budget
            write_json(out / TM.EIGEN_SPEC_JSON, s)
            return out
        monkeypatch.setattr(P3AT, '_spec_dir', spec_dir)
        r2 = P3AT.Run(t, monkeypatch, P3AT.Fake(t, monkeypatch), site='tnas', worker=None,
                      env=None)
        assert r2.rc == 0, capsys.readouterr().err


def _c3_toolrun(tmp, mp):
    run = P2T.ToolRun(tmp, mp)
    p = run.run / TM.EIGEN_SPEC_JSON
    s = json.loads(p.read_text())
    _label_c3(s)
    write_json(p, s)
    return run


def _eexport(run, *extra):
    return TM.main(['eigen', 'export', '--run-dir', str(run.run), '--out-dir', str(run.out),
                    '--volumes', str(run.vol), *extra])


def test_eigen_export_of_c3_carries_the_label(tmp_path, monkeypatch, capsys):
    """eigen export of a c3 run: the manifest carries deck_label 'c3', c3's
    deck_files_sha256 and the spec's of_record; manifest_deck reads it as c3;
    a c2 export has no label; --deck-record with a c3 run is refused."""
    run = _c3_toolrun(tmp_path, monkeypatch)
    assert _eexport(run) == 0, capsys.readouterr().err
    m = json.loads((run.out / 'manifest.json').read_text())
    assert m[TM.DECK_LABEL] == 'c3' and m['deck_files_sha256'] == C3_PINS
    assert m['of_record'] is True and TM.manifest_deck(m) == 'c3'
    c2 = P2T.ToolRun(tmp_path / 'c2', monkeypatch)
    assert _eexport(c2) == 0, capsys.readouterr().err
    m2 = json.loads((c2.out / 'manifest.json').read_text())
    assert TM.DECK_LABEL not in m2 and TM.manifest_deck(m2) == 'c2'
    run3 = _c3_toolrun(tmp_path / 'r3', monkeypatch)
    rec = tmp_path / 'rec.json'
    rec.write_text('{}\n')
    assert _eexport(run3, '--deck-record', str(rec)) == 2
    assert 'this one is of deck c3' in capsys.readouterr().err


# ---------------------------------------------------------------- analyze

C3_KS = (1.02311, 1.02318, 1.02322, 1.02327, 1.02335)
SEEDS5 = (1, 2, 3, 4, 5)


def _neut_specs(tmp, deck='c3'):
    for lab in ('run_a', 'run_b'):
        d = tmp / lab
        d.mkdir(parents=True, exist_ok=True)
        s = {'kind': 'msre eigen run spec', 'phase': 'TFM-MSRE P2'}
        if deck == 'c3':
            _label_c3(s)
        write_json(d / TM.EIGEN_SPEC_JSON, s)


def _c3_exports(tmp, decks, seeds=SEEDS5, **kw):
    out = []
    for s, dk in zip(seeds, decks):
        x = P3AT.nec_export(tmp, seed=s, budget_name='production', of_record=True, **kw)
        if dk == 'c3':
            x.edit(lambda m: _label_c3(m, 'manifest'))
        out.append(x)
    return out


def _xb1_dir(tmp, files=None) -> Path:
    d = tmp / 'sb'
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / TM.EIGEN_SPEC_JSON, {
        'kind': 'msre eigen run spec', 'phase': 'TFM-MSRE P2', 'budget_name': 'salt-baseline',
        'deck': {'files': {n: {'sha256': h} for n, h in (files or C3_PINS).items()}},
        'deck_variant': {'variant': 'c2-sa', 'record': {'sha256': SA_RECORD_SHA256}}})
    write_json(d / TM.EIGEN_RUN_JSON, {'kind': TM.KIND_EIGEN_RUN, 'site': 'necluster'})
    return d


def _xb1_names(tmp) -> dict:
    """The names (spec, run record, statepoint sha256) of the stand-in salt-baseline run
    directory tmp/sb (written by _xb1_dir; the same bytes each time)."""
    d = _xb1_dir(Path(tmp))
    return {'spec_sha256': sha256(d / TM.EIGEN_SPEC_JSON),
            'run_record_sha256': sha256(d / TM.EIGEN_RUN_JSON), 'statepoint_sha256': 's' * 64}


def _c3_brec(tmp, *, kp=(1.01650, 2.0e-4), named=None, **over) -> Path:
    """A c3 baseline record (the `baseline record` of the c3 I6) naming the
    stubbed salt-baseline run."""
    named = named or _xb1_names(tmp)
    rec = {'kind': TM.KIND_BASELINE, 'phase': TM.PHASE_P12, TM.DECK_LABEL: 'c3', 'pass': True,
           'I6': {'pass': True, 'k_p': list(kp),
                  'values': {'pins': {'build': {'got': dict(P2T.BUILD), 'equal': True}}}},
           'I5': {'reference': dict(named)}}
    rec.update(over)
    p = tmp / 'c3_baseline' / TM.BASELINE_JSON
    p.parent.mkdir(parents=True, exist_ok=True)
    write_json(p, rec)
    return p


def _c3_analyze(tmp, mp, *, decks=('c3',) * 5, neut='c3', k_sb=None, sd_sb=1.71e-4,
                xb1=True, brec=True, xb_files=None, extra=(), neut_of_record=True, seeds=SEEDS5,
                **kw):
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    _neut_specs(tmp, neut)
    kbar = statistics.mean(C3_KS)
    ex = _c3_exports(tmp, decks, seeds)
    args = list(extra)
    xbd = _xb1_dir(tmp, xb_files)
    names = _xb1_names(tmp) if xb_files is None else {
        'spec_sha256': sha256(xbd / TM.EIGEN_SPEC_JSON),
        'run_record_sha256': sha256(xbd / TM.EIGEN_RUN_JSON), 'statepoint_sha256': 's' * 64}
    r5 = _i5_readings(tmp, mp, k=(kbar if k_sb is None else k_sb, sd_sb), names=names)
    if xb1:
        args += ['--xb1-baseline', str(xbd), '--i5-readings', str(r5)]
    if brec:
        args += ['--baseline-record', str(brec if isinstance(brec, Path)
                                          else _c3_brec(tmp, named=names))]
    return P3AT.Analyze(tmp, mp, exports=ex, ks=C3_KS[:len(seeds)], baseline=None,
                        neut_of_record=neut_of_record, extra=args, **kw)


def _xb_z(kbar, se, k0, sd0):
    return abs(kbar - k0) / math.sqrt(se ** 2 + sd0 ** 2)


def test_eigen_analyze_c3_gate_record_of_record(tmp_path, monkeypatch, capsys):
    """Card C3, R8: five c3 production replicas of record, a neutrality pair
    of record of c3, Sa's salt-baseline as XB1 (z here 0) and a c3 baseline
    record (R6 evaluated) give a c3 gate record of record carrying deck_label
    'c3', the deck_of_record entry, c3's deck_files_sha256 and the rule; the
    manifest names both inputs; msrnoise's reader accepts it with no
    refusal and no warning (of record)."""
    a = _c3_analyze(tmp_path, monkeypatch)
    assert a.rc == 0, capsys.readouterr().err
    assert a.analysis['of_record'] is True and a.analysis[TM.DECK_LABEL] == 'c3'
    assert a.analysis['of_record_rule'] == TM.C3_OF_RECORD_RULE
    assert a.analysis['deck_of_record'] == TM.c3_spec_entry()['deck_of_record']
    assert a.man[TM.DECK_LABEL] == 'c3' and a.man['deck_files_sha256'] == C3_PINS
    assert a.man['inputs']['xb1_baseline']['run_record_sha256'] == sha256(
        tmp_path / 'sb' / TM.EIGEN_RUN_JSON)
    assert a.man['inputs']['baseline_record']['sha256'] == sha256(
        tmp_path / 'c3_baseline' / TM.BASELINE_JSON)
    assert a.gates['XB1_k_vs_I5']['evaluated'] is True
    assert a.gates['XB1_k_vs_I5']['equals_pinned_i5'] is True       # the (patched) pins' run
    assert a.gates['R6_prompt_k']['evaluated'] is True
    gr = V.load_gate_record(a.d, sha256(a.d / 'manifest.json'))
    assert gr.record.refusals == [] and gr.record.warnings == []
    capsys.readouterr()


@pytest.mark.parametrize('dk,reading,ok', [(0.0, 'consistent', True),
                                            (2.5, 'recorded (2 < z <= 3)', True),
                                            (3.5, 'not consistent', False)])
def test_eigen_analyze_c3_xb1(tmp_path, monkeypatch, capsys, dk, reading, ok):
    """XB1 of c3 against Sa's salt-baseline: z = |kbar - k_b| / sqrt(se^2 +
    sd_b^2) by this module (se the replicas' sd over sqrt 5), consistent at
    z <= 2, recorded at 2 < z <= 3, false above; the gate record is of
    record only when XB1 passes (M14; c2's rule asks only that XB1 be
    evaluated)."""
    kbar = statistics.mean(C3_KS)
    se = statistics.stdev(C3_KS) / math.sqrt(5)
    sd_b = 1.71e-4
    k_b = kbar + dk * math.sqrt(se ** 2 + sd_b ** 2)
    a = _c3_analyze(tmp_path, monkeypatch, k_sb=k_b, sd_sb=sd_b)
    assert a.rc == 0, capsys.readouterr().err
    g = a.gates['XB1_k_vs_I5']
    z = _xb_z(kbar, se, k_b, sd_b)
    assert g['evaluated'] is True and abs(g['z'] - z) <= 1e-9 * max(z, 1e-12) + 1e-12
    assert g['pass'] is ok and g['reading'].startswith(reading)
    assert a.analysis['of_record'] is ok
    capsys.readouterr()


def test_eigen_analyze_c3_without_r6_is_not_of_record(tmp_path, monkeypatch, capsys):
    """M15: without the c3 baseline record R6 is not evaluated and the c3 gate
    record is not of record, although c2's rule (production seeds 1-5 of
    record, the pair of record, XB1 evaluated) holds; without --xb1-baseline
    XB1 is not evaluated either."""
    a = _c3_analyze(tmp_path, monkeypatch, brec=False)
    assert a.rc == 0, capsys.readouterr().err
    assert a.gates['R6_prompt_k']['evaluated'] is False
    assert a.gates['XB1_k_vs_I5']['evaluated'] is True and a.gates['XB1_k_vs_I5']['pass'] is True
    assert a.analysis['of_record'] is False and a.analysis[TM.DECK_LABEL] == 'c3'
    b = _c3_analyze(tmp_path / 'b', monkeypatch, brec=False, xb1=False)
    assert b.rc == 0, capsys.readouterr().err
    assert b.gates['XB1_k_vs_I5']['evaluated'] is False and b.analysis['of_record'] is False
    c = _c3_analyze(tmp_path / 'c', monkeypatch, neut_of_record=False)
    assert c.rc == 0, capsys.readouterr().err
    assert c.analysis['of_record'] is False
    capsys.readouterr()


def test_eigen_analyze_c3_r6_reading(tmp_path, monkeypatch, capsys):
    """R6 of c3 against the c3 I6 of the baseline record: the difference of
    the TFM prompt k (C2, mean over replicas) and the I6 k_p, consistent
    within max(3 sd_comb, 3e-4); a k_p far off reads not consistent (a
    prompt-k register entry, reported) and leaves the record of record."""
    kp_tfm = statistics.mean(0.9846 + 1e-4 * i for i in range(5))
    a = _c3_analyze(tmp_path, monkeypatch, brec=_c3_brec(tmp_path, kp=(kp_tfm + 1e-4, 1e-4)))
    assert a.rc == 0, capsys.readouterr().err
    r6 = a.gates['R6_prompt_k']
    assert r6['evaluated'] is True and r6['reading'] == 'consistent'
    assert abs(r6['difference'] + 1e-4) <= 1e-12
    b = _c3_analyze(tmp_path / 'b', monkeypatch,
                    brec=_c3_brec(tmp_path / 'b', kp=(kp_tfm + 0.01, 1e-4)))
    assert b.rc == 0, capsys.readouterr().err
    assert b.gates['R6_prompt_k']['reading'].startswith('not consistent')
    assert b.analysis['of_record'] is True
    capsys.readouterr()


def test_c3_of_record_rule_unit():
    """C3_OF_RECORD_RULE (M14, M15): c2's rule and R2, R3, R4, the
    refinement pass, XB1 evaluated and passing, R6 evaluated; any one
    missing makes it false."""
    ok = {'R2_neutrality': {'pass': True}, 'R3_beta': {'pass': True},
          'R4_lambda': {'pass': True}, 'R4_refinement': {'pass': True},
          'XB1_k_vs_I5': {'evaluated': True, 'pass': True},
          'R6_prompt_k': {'evaluated': True, 'pass': None}}
    assert TM.c3_of_record(True, ok) is True
    assert TM.c3_of_record(False, ok) is False
    for key, field, bad in (('R2_neutrality', 'pass', False), ('R3_beta', 'pass', False),
                            ('R4_lambda', 'pass', False), ('R4_refinement', 'pass', False),
                            ('XB1_k_vs_I5', 'evaluated', False), ('XB1_k_vs_I5', 'pass', False),
                            ('XB1_k_vs_I5', 'pass', None), ('R6_prompt_k', 'evaluated', False),
                            ('R3_beta', 'pass', None)):
        g = json.loads(json.dumps(ok))
        g[key][field] = bad
        assert TM.c3_of_record(True, g) is False, (key, field, bad)


def _an_refusal(case, tmp, mp):
    """(kwargs of _c3_analyze, message)."""
    if case == 'replicas of c2 and c3':
        return {'decks': ('c3', 'c2')}, 'more than one deck'
    if case == '--deck c3 over c2 replicas':
        return {'decks': ('c2',) * 2, 'neut': 'c2', 'xb1': False, 'brec': False,
                'extra': ('--deck', str(C3_DECK))}, '--deck is the deck c3, the replicas are'
    if case == '--deck c2 over c3 replicas':
        return {'extra': ('--deck', str(C2_DECK))}, '--deck is the deck c2, the replicas are'
    if case == 'an XB1 baseline of c2':
        return {'xb_files': TM.DECK_PINS['c2'], 'brec': False}, 'a salt-baseline of another deck'
    if case == 'a baseline record naming another salt-baseline':
        return {'brec': _c3_brec(tmp, named={'run_record_sha256': 'q' * 64,
                                             'spec_sha256': 'p' * 64,
                                             'statepoint_sha256': 's' * 64})}, \
            'is not the salt-baseline the c3 baseline record names'
    if case == 'a baseline record without --xb1-baseline':
        return {'xb1': False}, 'needs --xb1-baseline'
    if case == "c2's P1 baseline record":
        p = tmp / 'p1' / 'baseline_record.json'
        p.parent.mkdir(parents=True)
        sha = write_json(p, P2T.stub_baseline_record((0.98463880, 0.00022002)))
        mp.setattr(TM, 'BASELINE_SHA256', sha)
        return {'brec': p}, 'not a baseline record of deck c3'
    if case == 'a c3 baseline record that does not pass':
        return {'brec': _c3_brec(tmp, **{'pass': False})}, 'does not pass'
    if case == 'neutrality runs of c2':
        return {'neut': 'c2'}, 'is of another deck'
    if case == 'a deck record with c3 replicas':
        rec = tmp / 'rec.json'
        rec.write_text('{}\n')
        return {'extra': ('--deck-record', str(rec))}, '--deck-record'
    raise AssertionError(case)


AN_REFUSALS = ['replicas of c2 and c3', '--deck c3 over c2 replicas', '--deck c2 over c3 replicas',
               'an XB1 baseline of c2', 'a baseline record naming another salt-baseline',
               'a baseline record without --xb1-baseline', "c2's P1 baseline record",
               'a c3 baseline record that does not pass', 'neutrality runs of c2',
               'a deck record with c3 replicas']


@pytest.mark.parametrize('case', AN_REFUSALS)
def test_eigen_analyze_c3_refusals(tmp_path, monkeypatch, capsys, case):
    """M10-M13, M16, D5: eigen analyze exits 2 with no gate record on replicas
    of two decks, --deck of another deck than the replicas, an XB1 baseline
    whose spec is not on c3's bytes, a baseline record naming another run,
    c2's P1 record or a failing c3 record, neutrality runs of c2 beside c3
    replicas, and a deck record."""
    kw, why = _an_refusal(case, tmp_path, monkeypatch)
    kw.setdefault('decks', ('c3', 'c3'))
    a = _c3_analyze(tmp_path, monkeypatch, seeds=(1, 2), **kw)
    err = capsys.readouterr().err
    assert a.rc == 2, (case, err)
    assert why in err, (case, err)
    assert not (tmp_path / 'gates' / 'manifest.json').exists()


def test_eigen_analyze_c2_has_no_label(tmp_path, monkeypatch, capsys):
    """M5 (records): c2 replicas analyzed as before P12 write no deck_label or
    deck_of_record key and no of_record_rule."""
    a = P3AT.Analyze(tmp_path, monkeypatch)
    assert a.rc == 0, capsys.readouterr().err
    for d in (a.analysis, a.man):
        assert TM.DECK_LABEL not in d and 'deck_of_record' not in d and 'of_record_rule' not in d
    capsys.readouterr()


# ================================================================ 5. delayed columns

h5 = P7T.h5                                  # bank-reading fixture (h5py and the stand-in)


def test_dc_run_of_c3_on_tnas_is_refused(tmp_path, monkeypatch, capsys):
    """M9, D5: a c3 delayed-column run at --site tnas is refused before
    anything runs (exit 2, no run record); the c2 control runs there."""
    orig = P7T.dc_run_dir

    def c3_dir(tmp, **kw):
        d = orig(tmp, **kw)
        s = json.loads((d / TM.DC_SPEC_JSON).read_text())
        write_json(d / TM.DC_SPEC_JSON, _label_c3(s))
        return d
    monkeypatch.setattr(P7T, 'dc_run_dir', c3_dir)
    rc, calls, rec, refused, _ = P7T.run_harness(tmp_path, monkeypatch)
    err = capsys.readouterr().err
    assert rc == 2 and calls['run'] == 0 and rec is None and refused == [], err
    assert 'runs at --site necluster only' in err
    monkeypatch.setattr(P7T, 'dc_run_dir', orig)
    rc, calls, rec, _, _ = P7T.run_harness(tmp_path / 'c2', monkeypatch)
    assert rc == 0 and calls['run'] == 1 and TM.DECK_LABEL not in rec, capsys.readouterr().err


def _bank_labelled(world, name, label=None, entry=None):
    d, _ = P7T.write_bank_record(world.tmp / name, world.E, world.w, world.g)
    rec = json.loads((d / 'bank_energies.json').read_text())
    if label == 'c3':
        rec[TM.DECK_LABEL] = 'c3'
    if entry is not None:
        rec['deck_variant'] = entry
        rec['of_record'] = False
    return d, write_json(d / 'bank_energies.json', rec)


def _dcgen(world, out, deck, bank, record=None, seed=801, build='necluster'):
    bdir, bsha = bank
    rec = [] if record is None else ['--deck-record', str(record)]
    br = [] if build == 'necluster' else ['--build-record', str(world.tmp / 'br.json')]
    return TM.main(['delayed-columns', 'generate', '--budget', 'production', '--seed', str(seed),
                    '--banks', str(bdir), '--banks-sha256', bsha, '--deck', str(deck),
                    '--volumes', str(world.vol), '--out-dir', str(out), '--build', build,
                    *br, *rec])


def test_dc_generate_of_c3(tmp_path, monkeypatch, capsys):
    """delayed-columns generate on deck c3 with a c3 bank record: geometry and
    materials c3's bytes; the spec carries deck_label 'c3' and the
    deck_of_record entry, of record at seed 801 by c2's rule (803 not)."""
    world = P7T.World(tmp_path, monkeypatch)
    out = tmp_path / 'dc'
    assert _dcgen(world, out, C3_DECK, _bank_labelled(world, 'b3', 'c3')) == 0, \
        capsys.readouterr().err
    s = json.loads((out / TM.DC_SPEC_JSON).read_text())
    assert s[TM.DECK_LABEL] == 'c3' and s['deck_of_record']['deck'] == 'c3'
    assert s['of_record'] is True and 'deck_variant' not in s
    for n in ('geometry.xml', 'materials.xml'):
        assert (out / n).read_bytes() == (C3_DECK / n).read_bytes()
    assert _dcgen(world, tmp_path / 'dc2', C3_DECK, _bank_labelled(world, 'b3b', 'c3'),
                  seed=803) == 0
    assert json.loads((tmp_path / 'dc2' / TM.DC_SPEC_JSON).read_text())['of_record'] is False
    capsys.readouterr()


@needs_openmc
def test_d4_dc_inputs_of_c3_equal_the_sa_path(sa_variant, tmp_path, monkeypatch, capsys):
    """D4 (owl part, DC): from the same bank arrays, the c3 path (deck c3, a c3
    bank record) and the Sa path (the c2-sa variant deck with its record and
    a c2-sa bank record) write the four OpenMC inputs byte for byte; the
    specs differ only in the deck's identity and of_record."""
    world = P7T.World(tmp_path, monkeypatch)
    entry = TM._variant_entry(TM.load_deck_record(sa_variant['record']))
    a, b = tmp_path / 'c3', tmp_path / 'sa'
    assert _dcgen(world, a, C3_DECK, _bank_labelled(world, 'b3', 'c3')) == 0, \
        capsys.readouterr().err
    assert _dcgen(world, b, sa_variant['deck'], _bank_labelled(world, 'bsa', entry=entry),
                  record=sa_variant['record']) == 0, capsys.readouterr().err
    for n in TM.P.RUN_INPUTS:
        assert (a / n).read_bytes() == (b / n).read_bytes(), n
    sa_, sb_ = (json.loads((d / TM.DC_SPEC_JSON).read_text()) for d in (a, b))
    differ = {k for k in set(sa_) | set(sb_) if sa_.get(k) != sb_.get(k)}
    assert differ <= {'deck_label', 'deck_of_record', 'deck_variant', 'of_record', 'banks',
                      'deck', 'deck_dir', 'generated', 'host', 'tool'}, differ
    assert sa_['inputs_sha256'] == sb_['inputs_sha256']


@pytest.mark.parametrize('case', ['c3 deck with c2 banks', 'c2 deck with c3 banks',
                                  'c3 deck on the p7b2 build'])
def test_dc_generate_c3_refusals(tmp_path, monkeypatch, capsys, case):
    """M20, D5: the bank record and the deck are of one deck (c3 deck with a c2
    bank record and the reverse), and deck c3 runs on the necluster build
    only. Exit 2, no run directory."""
    world = P7T.World(tmp_path, monkeypatch)
    deck, bank, build, why = {
        'c3 deck with c2 banks': lambda: (C3_DECK, world.bank, 'necluster',
                                          'the bank record is of the deck c2, the deck is c3'),
        'c2 deck with c3 banks': lambda: (C2_DECK, _bank_labelled(world, 'b3', 'c3'), 'necluster',
                                          'the bank record is of the deck c3, the deck is c2'),
        'c3 deck on the p7b2 build': lambda: (C3_DECK, _bank_labelled(world, 'b3', 'c3'), 'p7b2',
                                              'runs on the build')}[case]()
    out = tmp_path / 'dc'
    assert _dcgen(world, out, deck, bank, build=build) == 2, case
    assert why in capsys.readouterr().err
    assert not out.exists()


def test_dc_export_of_c3_carries_the_label(tmp_path, monkeypatch, capsys):
    """delayed-columns export of a c3 run: the kernel manifest carries
    deck_label 'c3' and c3's deck_files_sha256 (manifest_deck c3); the c2
    kernel has no label."""
    world = P7T.World(tmp_path, monkeypatch)
    r = P7T.DCRun(world, spec_edit=lambda s: _label_c3(s))
    assert r.export() == 0, capsys.readouterr().err
    m = json.loads((r.out / 'manifest.json').read_text())
    assert m[TM.DECK_LABEL] == 'c3' and m['deck_files_sha256'] == C3_PINS
    assert TM.manifest_deck(m) == 'c3'
    r2 = P7T.DCRun(world, name='c2run')
    assert r2.export() == 0, capsys.readouterr().err
    assert TM.DECK_LABEL not in json.loads((r2.out / 'manifest.json').read_text())


def _c3_run_beside(sp: Path, seed: int, *, spec_seed=None, budget='production', of_record=True,
                   run_sha=None, site='necluster', label=True):
    """A c3 production run directory around a final bank: the spec (deck
    label, budget, seed), run_info naming the statepoint's sha256 and the
    run record (necluster)."""
    rd = sp.parent
    s = {'kind': 'msre eigen run spec', 'phase': 'TFM-MSRE P2', 'budget_name': budget,
         'settings': {'seed': seed if spec_seed is None else spec_seed}, 'of_record': of_record}
    if label:
        _label_c3(s)
    write_json(rd / TM.EIGEN_SPEC_JSON, s)
    write_json(rd / TM.B.RUN_INFO, {'tool': 'tfm_b run', 'returncode': 0,
                                    'statepoints_sha256': {sp.name: run_sha or sha256(sp)}})
    write_json(rd / TM.EIGEN_RUN_JSON, {'kind': TM.KIND_EIGEN_RUN, 'error': None, 'site': site,
                                        'prerun_check': {'pass': True}})


def test_dc_banks_of_c3_runs(h5, tmp_path, monkeypatch, capsys):
    """delayed-columns banks on five c3 production runs, read in place: the
    bank record carries deck_label 'c3', per seed the run it came from
    (c3_run) and no c2 pin of record; at --site local it is not of record;
    at --site necluster (site stubbed) with every run of record it is, and a
    run not of record makes it not of record. load_bank_record reads its deck
    as c3."""
    bk = P7T.Banks(tmp_path, monkeypatch)
    for s, p, _ in bk.items:
        _c3_run_beside(p, s)
    out = tmp_path / 'local'
    assert bk.run(out) == 0, capsys.readouterr().err
    r = json.loads((out / 'bank_energies.json').read_text())
    assert r[TM.DECK_LABEL] == 'c3' and r['deck_of_record']['deck'] == 'c3'
    assert r['of_record'] is False
    assert [p['seed'] for p in r['per_seed']] == [1, 2, 3, 4, 5]
    assert [Path(p['c3_run']['run_dir']).name for p in r['per_seed']] == [
        f'seed{s}' for s in SEEDS5]
    assert all(p['pin_of_record'] is None and p['c3_run']['of_record'] is True
               for p in r['per_seed'])
    assert TM.load_bank_record(out, sha256(out / 'bank_energies.json'))['deck'] == 'c3'
    nec = {'site': 'necluster', 'site_label': 'necluster worker 1', 'worker_index': 1,
           'env_record': None}
    monkeypatch.setattr(TM, '_dc_site', lambda args, local_ok: dict(nec))
    tree = ('--tree-commit', 'f' * 40, '--tree-archive-sha256', 'a' * 64)
    out = tmp_path / 'nec'
    assert bk.run(out, site=('--site', 'necluster'), extra=tree) == 0, capsys.readouterr().err
    assert json.loads((out / 'bank_energies.json').read_text())['of_record'] is True
    _c3_run_beside(bk.items[2][1], 3, of_record=False)
    out = tmp_path / 'nec2'
    assert bk.run(out, site=('--site', 'necluster'), extra=tree) == 0, capsys.readouterr().err
    assert json.loads((out / 'bank_energies.json').read_text())['of_record'] is False
    capsys.readouterr()


@pytest.mark.parametrize('case', ['a spec seed differs from the bank seed',
                                  'a pilot run', 'one run of c2 among c3 runs',
                                  'the pin is not the run record\'s'])
def test_dc_banks_of_c3_refusals(h5, tmp_path, monkeypatch, capsys, case):
    """M17, M18, M19: c3 banks are the final banks of c3 production runs of
    their own seed, every --bank of one deck, each pin the sha256 its run
    record names. Exit 2, no output directory."""
    bk = P7T.Banks(tmp_path, monkeypatch)
    for s, p, _ in bk.items:
        _c3_run_beside(p, s)
    s, p, _ = bk.items[3]
    why = {'a spec seed differs from the bank seed': 'the bank seed is 4',
           'a pilot run': "budget 'pilot'",
           'one run of c2 among c3 runs': 'more than one deck',
           "the pin is not the run record's": 'is not the sha256 its run record names'}[case]
    if case == 'a spec seed differs from the bank seed':
        _c3_run_beside(p, s, spec_seed=5)
    elif case == 'a pilot run':
        _c3_run_beside(p, s, budget='pilot')
    elif case == 'one run of c2 among c3 runs':
        (p.parent / TM.EIGEN_SPEC_JSON).unlink()
    else:
        _c3_run_beside(p, s, run_sha='0' * 64)
    out = tmp_path / 'out'
    assert bk.run(out) == 2, case
    assert why in capsys.readouterr().err, case
    assert not out.exists()


@pytest.mark.parametrize('orig,rerun,ok', [('c3', None, False), (None, 'c3', False),
                                           ('c3', 'c3', True), (None, None, True)])
def test_dc_merge_needs_one_deck(tmp_path, monkeypatch, capsys, orig, rerun, ok):
    """M32: merge refuses an original and a rerun of decks c2 and c3 (all else
    equal); a pair of c3 kernels merges, as a pair of c2 kernels does."""
    world = P7T.World(tmp_path, monkeypatch)
    mg = P7T.Merge(world)
    for k, v in ((P7T.Kernel(mg.o.out), orig), (P7T.Kernel(mg.r.out), rerun)):
        if v == 'c3':
            k.edit(lambda m: _label_c3(m, 'manifest'))
    rc = mg.run()
    err = capsys.readouterr().err
    assert rc == (0 if ok else 2), err
    if not ok:
        assert 'the rerun differs from the original in' in err
        assert not (mg.out / 'manifest.json').exists()


def _cmp(tmp, mp, k_deck, e_deck):
    ex = P7T.fake_exports()
    ks = P7T.fake_kernels(ex)
    for d, lab in [*((k, k_deck) for k in ks), *((e, e_deck) for e in ex)]:
        if lab == 'c3':
            _label_c3(d.manifest, 'manifest')
    for k in ks:
        k.key = (TM.PHASE_P7, TM.KIND_DC_EXPORT, TM.ARTIFACT_SCHEMA_VERSION)
    for e in ex:
        e.key = ('TFM-MSRE P2', TM.KIND_EIGEN_EXPORT, TM.ARTIFACT_SCHEMA_VERSION)
    by_path = {str(d.root): d for d in ks + ex}
    mp.setattr(P7T.tfm, 'open_artifact', lambda p: by_path[str(p)])
    out = tmp / 'cmp'
    rc = TM.main(['delayed-columns', 'compare', '--kernels', *(str(k.root) for k in ks),
                  '--exports', *(str(e.root) for e in ex), '--out-dir', str(out)])
    return rc, out


@pytest.mark.parametrize('k_deck,e_deck,ok', [('c3', None, False), (None, 'c3', False),
                                              ('c3', 'c3', True), (None, None, True)])
def test_dc_compare_needs_one_deck(tmp_path, monkeypatch, capsys, k_deck, e_deck, ok):
    """M33: compare refuses kernels and exports of two decks; c3 kernels
    against c3 exports write a record with deck_label 'c3', c2 against c2
    one without."""
    rc, out = _cmp(tmp_path, monkeypatch, k_deck, e_deck)
    err = capsys.readouterr().err
    assert rc == (0 if ok else 2), err
    if ok:
        rec = json.loads((out / TM.DC6_JSON).read_text())
        assert (rec.get(TM.DECK_LABEL) == 'c3') is (k_deck == 'c3')
    else:
        assert 'more than one deck' in err and not (out / TM.DC6_JSON).exists()


# ================================================================ 6. time kernels

class C3Runs:
    """Five c3 production runs of record (seeds 1-5), each a run directory
    with the synthetic inputs, a final bank in OpenMC's source dtype
    (test_tfm_msre_p10a's rerun_bank), the spec (deck_label c3, production,
    of record), run_info (necluster binary, 12 threads) and the run record
    (necluster); BK3's minimum patched to 10 sites and P3_BANK_SITES to n."""

    def __init__(self, tmp: Path, mp, n=24):
        self.tmp, self.mp, self.n = Path(tmp), mp, n
        mp.setattr(TM, 'P3_BANK_SITES', n)
        mp.setattr(TM, 'BK3_MIN_SITES', 10)
        if not HAVE_OPENMC:
            mp.setitem(sys.modules, 'openmc', P10AT.stand_in_openmc())
        self.dirs, self.banks, self.pins = {}, {}, {}
        for s in SEEDS5:
            rd = self.tmp / 'c3runs' / f'seed{s}'
            rd.mkdir(parents=True)
            for nm, txt in P10AT.XMLS.items():
                (rd / nm).write_text(txt)
            b = P10AT.rerun_bank(s, n)
            sp = rd / 'statepoint.150.h5'
            P10AT.write_h5_bank(sp, b, {'source_present': np.int8(1),
                                        'secondary_birth_inheritance': np.int8(1)},
                                {'k_combined': np.array([1.0232 + 1e-5 * s, 3e-4])})
            inputs = {nm: sha256(rd / nm) for nm in P10AT.XMLS}
            write_json(rd / TM.EIGEN_SPEC_JSON, _label_c3({
                'kind': 'msre eigen run spec', 'phase': 'TFM-MSRE P2', 'budget_name': 'production',
                'settings': {'seed': s}, 'of_record': True, 'inputs_sha256': inputs}))
            write_json(rd / TM.B.RUN_INFO, {
                'tool': 'tfm_b run', 'returncode': 0, 'OMP_NUM_THREADS': '12',
                'inputs_sha256': inputs, 'statepoints_sha256': {sp.name: sha256(sp)},
                'openmc_binary': P10AT.bin_rec(NB), 'wall_time_s': 3000.0 + s})
            write_json(rd / TM.EIGEN_RUN_JSON, {
                'kind': TM.KIND_EIGEN_RUN, 'error': None, 'site': 'necluster',
                'site_label': f'necluster worker {s - 1}',
                'prerun_check': {'pass': True, 'build_of_record': {'name': 'necluster',
                                                                   'equal': True}},
                'preflight': {'pass': True}})
            self.dirs[s], self.banks[s], self.pins[s] = rd, b, sha256(sp)

    def dc_banks(self, name='dcb') -> tuple[Path, str]:
        out = self.tmp / name
        argv = ['delayed-columns', 'banks', '--out-dir', str(out), '--site', 'local']
        for s in SEEDS5:
            argv += ['--bank', str(s), str(self.dirs[s] / 'statepoint.150.h5'), self.pins[s]]
        assert TM.main(argv) == 0
        return out, sha256(out / TM.BANK_JSON)

    def tk_banks(self, out, dc=None, runs=None, extra=()) -> int:
        dc = dc or self.dc_banks()
        argv = ['time-kernels', 'banks', '--out-dir', str(out), '--site', 'local',
                '--dc-banks', str(dc[0]), '--dc-banks-sha256', dc[1]]
        for s, rd in (runs or self.dirs).items():
            argv += ['--run', str(s), str(rd)]
        return TM.main(argv + list(extra))


@needs_h5py
def test_tk_banks_of_c3_reads_the_runs_in_place(tmp_path, monkeypatch, capsys):
    """Card C3: time-kernels banks --run on the five c3 production runs with
    the c3 delayed-born bank record: RB1 (in place) to RB4 pass; the record
    carries deck_label 'c3', no P7a bank record, the c3 bank record by
    sha256; source.h5 is the five banks in seed order at t = 0; the record
    reads as deck c3 for generate."""
    w = C3Runs(tmp_path, monkeypatch)
    dc = w.dc_banks()
    out = tmp_path / 'tk'
    assert w.tk_banks(out, dc) == 0, capsys.readouterr().err
    rec = json.loads((out / TM.TK_BANKS_JSON).read_text())
    assert rec['checks'] == {'RB1': True, 'RB2': True, 'RB3': True, 'RB4': True,
                             'all_five_seeds': True}
    assert rec[TM.DECK_LABEL] == 'c3' and rec['p7a_bank_record'] is None
    assert rec['dc_bank_record']['sha256'] == dc[1] and rec['of_record'] is False   # local
    assert rec['source_file']['seeds'] == [1, 2, 3, 4, 5]
    assert rec['source_file']['statepoint_sha256'] == [w.pins[s] for s in SEEDS5]
    import h5py
    with h5py.File(out / 'source.h5', 'r') as f:
        back = f['source_bank'][()]
    want = np.concatenate([w.banks[s] for s in SEEDS5])
    assert np.all(back['time'] == 0.0)
    for fld in ('E', 'wgt', 'delayed_group', 'particle'):
        assert np.array_equal(back[fld], want[fld]), fld
    assert TM.load_tk_bank_record(out, sha256(out / TM.TK_BANKS_JSON))['deck'] == 'c3'
    capsys.readouterr()


def _tk_case(case, w: C3Runs, tmp):
    """(argv runner, message) of a time-kernels banks refusal."""
    if case == '--rerun with a c3 run':
        argv = ['time-kernels', 'banks', '--out-dir', str(tmp / 'out'), '--site', 'local']
        for s in SEEDS5:
            argv += ['--rerun', str(s), str(w.dirs[s]), str(w.dirs[s])]
        return (lambda: TM.main(argv)), 'not a run of deck c2'
    if case == '--dc-banks of deck c2':
        world_E = np.linspace(1e5, 2e6, 3000)
        d, sha = P7T.write_bank_record(tmp / 'c2banks', world_E, np.ones(3000),
                                       (np.arange(3000) % 6 + 1).astype(np.int32))
        return (lambda: w.tk_banks(tmp / 'out', (d, sha))), 'a bank record of the deck c2'
    if case == '--run with a c2 run':
        s = json.loads((w.dirs[2] / TM.EIGEN_SPEC_JSON).read_text())
        s.pop(TM.DECK_LABEL)
        s.pop('deck')
        dc = w.dc_banks()
        write_json(w.dirs[2] / TM.EIGEN_SPEC_JSON, s)
        return (lambda: w.tk_banks(tmp / 'out', dc)), 'not a run of deck c3'
    if case == '--run without --dc-banks':
        argv = ['time-kernels', 'banks', '--out-dir', str(tmp / 'out'), '--site', 'local']
        for s in SEEDS5:
            argv += ['--run', str(s), str(w.dirs[s])]
        return (lambda: TM.main(argv)), 'needs --dc-banks'
    if case == '--run and --rerun':
        return (lambda: w.tk_banks(tmp / 'out', extra=('--rerun', '1', str(w.dirs[1]),
                                                       str(w.dirs[1])))), 'exclude each other'
    if case == '--run of seed 6':
        runs = dict(w.dirs)
        runs[6] = runs.pop(5)
        return (lambda: w.tk_banks(tmp / 'out', runs=runs)), 'the production seeds are'
    raise AssertionError(case)


TK_REFUSALS = ['--rerun with a c3 run', '--dc-banks of deck c2', '--run with a c2 run',
               '--run without --dc-banks', '--run and --rerun', '--run of seed 6']


@needs_h5py
@pytest.mark.parametrize('case', TK_REFUSALS)
def test_tk_banks_c3_refusals(tmp_path, monkeypatch, capsys, case):
    """M21, M22, D5: a c3 run never enters the c2 rerun path (RB1 against
    P3), c3's RB2 is against its own delayed-born bank record, never P7a's
    c2 pins (any c2 bank record refused), every --run is a c3 run, --run
    needs --dc-banks and excludes --rerun, seeds 1-5 only. Exit 2, no
    output."""
    w = C3Runs(tmp_path, monkeypatch)
    run, why = _tk_case(case, w, tmp_path)
    capsys.readouterr()
    assert run() == 2, case
    assert why in capsys.readouterr().err, case
    assert not (tmp_path / 'out' / TM.TK_BANKS_JSON).exists()


def test_c3_rb2_record_needs_the_record_count():
    """M23: RB2 of c3 passes only when the statepoint's delayed-born sites
    equal the record's arrays bitwise AND their count equals the bank
    record's per-seed count; a count off by one, a site's energy changed in
    its last bit, or a site missing fails it."""
    b = P10AT.rerun_bank(3, 40)
    ref = P10AT.own_delayed(b)
    n = int(ref['E'].size)
    assert TM.c3_rb2_record(3, b, ref, n)['pass'] is True
    r = TM.c3_rb2_record(3, b, ref, n + 1)
    assert r['pass'] is False and r['counts'] == {'statepoint': n, 'bank_record_arrays': n,
                                                  'bank_record_count': n + 1}
    E = ref['E'].copy()
    E[0] = np.nextafter(E[0], np.inf)
    assert TM.c3_rb2_record(3, b, dict(ref, E=E), n)['pass'] is False
    short = {k: v[1:] for k, v in ref.items()}
    assert TM.c3_rb2_record(3, b, short, n - 1)['pass'] is False


@needs_h5py
def test_tk_banks_c3_rb2_count_from_the_bank_record(tmp_path, monkeypatch, capsys):
    """M23 (command): a c3 bank record whose per-seed count of seed 2 is off
    by one (arrays unchanged, the record re-pinned) fails RB2 for that seed:
    exit 1, the record written with RB2 false."""
    w = C3Runs(tmp_path, monkeypatch)
    d, _ = w.dc_banks()
    rec = json.loads((d / TM.BANK_JSON).read_text())
    for p in rec['per_seed']:
        if int(p['seed']) == 2:
            p['delayed_born_sites'] += 1
    sha = write_json(d / TM.BANK_JSON, rec)
    out = tmp_path / 'tk'
    assert w.tk_banks(out, (d, sha)) == 1, capsys.readouterr().err
    r = json.loads((out / TM.TK_BANKS_JSON).read_text())
    assert r['checks']['RB2'] is False and r['of_record'] is False
    assert [p['seed'] for p in r['per_seed'] if not p['RB2']['pass']] == [2]
    capsys.readouterr()


def _tk_bank_c3(world, name='c3banks', label=True):
    d, _ = P10AT.bank_record(world.tmp / name)
    rec = json.loads((d / TM.TK_BANKS_JSON).read_text())
    if label:
        rec[TM.DECK_LABEL] = 'c3'
        rec['source_file']['seeds'] = list(SEEDS5)
        rec['source_file']['statepoint_sha256'] = [
            world.replicas[s].m()['statepoint_sha256'] for s in SEEDS5]
    return d, write_json(d / TM.TK_BANKS_JSON, rec)


def _tkgen(world, out, deck, banks, budget='pilot', seed=900):
    return TM.main(['time-kernels', 'generate', '--budget', budget, '--seed', str(seed),
                    '--banks', str(banks[0]), '--banks-sha256', banks[1], '--deck', str(deck),
                    '--out-dir', str(out)])


@needs_h5py
def test_tk_generate_of_c3(tmp_path, monkeypatch, capsys):
    """time-kernels generate on deck c3 with a c3 time-kernel bank record:
    geometry and materials c3's bytes, the spec with deck_label 'c3'; M24:
    deck c3 with a c2 bank record, and deck c2 with a c3 one, are refused
    (exit 2, no run directory)."""
    world = P10AT.World(tmp_path, monkeypatch)
    b3 = _tk_bank_c3(world)
    out = tmp_path / 'tk3'
    assert _tkgen(world, out, C3_DECK, b3) == 0, capsys.readouterr().err
    s = json.loads((out / TM.TK_SPEC_JSON).read_text())
    assert s[TM.DECK_LABEL] == 'c3' and s['deck_of_record']['deck'] == 'c3'
    for n in ('geometry.xml', 'materials.xml'):
        assert (out / n).read_bytes() == (C3_DECK / n).read_bytes()
    for deck, banks, why in ((C3_DECK, world.banks, 'is of the deck c2, the deck is c3'),
                             (C2_DECK, b3, 'is of the deck c3, the deck is c2')):
        o = tmp_path / ('bad' + deck.name)
        assert _tkgen(world, o, deck, banks) == 2
        assert why in capsys.readouterr().err
        assert not o.exists()


def _c3_tk_world(tmp, mp):
    """test_tfm_msre_p10a's world made c3's: the five replicas labelled c3
    (deck files and deck sha256 c3's), the bank record labelled c3 naming
    their statepoints, generate on deck c3."""
    world = P10AT.World(tmp, mp)
    dsha = TM.P.deck_sha256(C3_DECK)
    for s in SEEDS5:
        e = world.replicas[s]
        e.edit(lambda m: (_label_c3(m, 'manifest'), m.update(deck_sha256=dsha)))
    world.banks = _tk_bank_c3(world)
    orig = P10AT.gen

    def gen(w, out, **kw):
        cmd = TM.main
        seen = {}

        def main(argv):
            argv = list(argv)
            i = argv.index('--deck')
            argv[i + 1] = str(C3_DECK)
            seen['argv'] = argv
            return cmd(argv)
        mp.setattr(TM, 'main', main)
        try:
            return orig(w, out, **kw)
        finally:
            mp.setattr(TM, 'main', cmd)
    mp.setattr(P10AT, 'gen', gen)
    return world


@needs_h5py
def test_tk_export_of_c3(tmp_path, monkeypatch, capsys):
    """M25: a c3 time kernel is exported against the c3 replicas whose
    statepoints its bank record names (exit 0, manifest deck_label 'c3'); the
    c2 P3 replicas (unlabelled) as its eigen reference are refused (exit 2,
    no manifest)."""
    world = _c3_tk_world(tmp_path, monkeypatch)
    r = P10AT.TKRun(world, seed=901)
    assert json.loads((r.run / TM.TK_SPEC_JSON).read_text())[TM.DECK_LABEL] == 'c3'
    assert r.export('C2') == 0, capsys.readouterr().err
    m = json.loads((world.tmp / 'k901_C2' / 'manifest.json').read_text())
    assert m[TM.DECK_LABEL] == 'c3'
    c2 = P10AT.World(tmp_path / 'c2', monkeypatch)
    out = tmp_path / 'kbad'
    assert TM.main(['time-kernels', 'export', '--run-dir', str(r.run), '--mesh', 'C1',
                    '--out-dir', str(out), '--p3-exports', *c2.replica_dirs()]) == 2
    assert 'an export of the deck c2' in capsys.readouterr().err
    assert not (out / 'manifest.json').exists()


@needs_h5py
def test_tk_coverage_of_c3(tmp_path, monkeypatch, capsys):
    """H1-T3 (REV-8d23436-01): `time-kernels coverage` reads a c3 pilot kernel's
    replicas through its own deck (the c3 statepoints its bank record names):
    exit 0 or 1 as CT2 decides, the record's p3_exports seeds 1-5. The c2
    replicas are refused as an export of the deck c2 (exit 2), with no
    coverage record."""
    world = _c3_tk_world(tmp_path, monkeypatch)
    r = P10AT.TKRun(world, seed=901, budget='pilot')
    assert r.export('C2', out=tmp_path / 'pilot_C2') == 0, capsys.readouterr().err
    (r.run / TM.B.RUN_LOG).write_text(
        ' Total time for initialization     = 1.0000e+02 seconds\n'
        ' Calculation Rate (active)         = 1500.0 particles/second\n')
    P10AT._sparsify(world)
    out = tmp_path / 'cov'
    rc = TM.main(['time-kernels', 'coverage', '--pilot', str(tmp_path / 'pilot_C2'),
                  '--pilot-run', str(r.run), '--mesh', 'C2', '--out-dir', str(out),
                  '--p3-exports', *world.replica_dirs()])
    assert rc in (0, 1), capsys.readouterr().err
    rec = json.loads((out / TM.TK_COVERAGE_JSON).read_text())
    assert [e['seed'] for e in rec['p3_exports']] == list(SEEDS5)
    assert rec['CT2']['proceed'] is (rec['CT2']['P_seed_s'] <= rec['CT2']['limit_s'])
    assert rc == (0 if rec['CT2']['proceed'] else 1)
    assert rec['CT2']['P_seed_s'] == pytest.approx(rec['N_seed'] / 1500.0 + 100.0, rel=1e-12)
    c2 = P10AT.World(tmp_path / 'c2', monkeypatch)
    bad = tmp_path / 'cov_bad'
    assert TM.main(['time-kernels', 'coverage', '--pilot', str(tmp_path / 'pilot_C2'),
                    '--pilot-run', str(r.run), '--mesh', 'C2', '--out-dir', str(bad),
                    '--p3-exports', *c2.replica_dirs()]) == 2
    assert 'an export of the deck c2' in capsys.readouterr().err
    assert not (bad / TM.TK_COVERAGE_JSON).exists()


@needs_h5py
def test_tk_p3_exports_by_deck(tmp_path, monkeypatch):
    """M25 (unit): tk_p3_exports for a c3 kernel takes c3 exports whose
    statepoints are the ones its bank record names, refuses c2 exports and
    c3 exports of other statepoints; for a c2 kernel it refuses c3 exports.
    tk_kernel_deck reads (c3, {seed: sha256}) off a c3 spec's source file."""
    world = _c3_tk_world(tmp_path, monkeypatch)
    sps = {s: world.replicas[s].m()['statepoint_sha256'] for s in SEEDS5}
    spec = _label_c3({'source_file': {'seeds': list(SEEDS5),
                                      'statepoint_sha256': [sps[s] for s in SEEDS5]}})
    assert TM.tk_kernel_deck(spec) == ('c3', sps)
    assert TM.tk_kernel_deck({}) == ('c2', None)
    dirs = world.replica_dirs()
    assert [r['seed'] for r in TM.tk_p3_exports(dirs, 'c3', sps)] == list(SEEDS5)
    with pytest.raises(ValueError, match='the state point is not the one the c3 bank record'):
        TM.tk_p3_exports(dirs, 'c3', {**sps, 3: '0' * 64})
    with pytest.raises(ValueError, match='an export of the deck c3, the kernel is of the deck c2'):
        TM.tk_p3_exports(dirs)
    c2 = P10AT.World(tmp_path / 'c2', monkeypatch)
    with pytest.raises(ValueError, match='an export of the deck c2, the kernel is of the deck c3'):
        TM.tk_p3_exports(c2.replica_dirs(), 'c3', sps)


# ================================================================ 7. baseline (I6 of c3)

FAKE_PINS = {'executable_sha256': 'e' * 64, 'libopenmc_sha256': 'l' * 64,
             'commit_hash_printed': 'c' * 40}


def _stub_build_record(mp):
    mp.setattr(TM.C, 'build_record_pins', lambda p: dict(
        FAKE_PINS, build_record={'path': str(p), 'sha256': 'b' * 64}))


@needs_openmc
def test_baseline_generate_of_c3(tmp_path, monkeypatch, capsys):
    """M26: baseline generate on deck c3 takes --kind i6 only (its I5 is Sa's
    salt-baseline, Q66): the I6 run directory holds c3's geometry and
    materials, a spec of record with deck_label 'c3'; --kind i5 exits 2 with
    no run directory; c2's I6 spec has no label."""
    _stub_build_record(monkeypatch)
    out = tmp_path / 'i6'
    assert TM.main(['baseline', 'generate', '--kind', 'i6', '--deck', str(C3_DECK),
                    '--out-dir', str(out)]) == 0, capsys.readouterr().err
    s = json.loads((out / TM.SPEC_JSON).read_text())
    assert s[TM.DECK_LABEL] == 'c3' and s['deck_of_record']['deck'] == 'c3'
    assert s['of_record'] is True and s['run_kind'] == 'i6' and TM.spec_deck(s) == 'c3'
    for n in ('geometry.xml', 'materials.xml'):
        assert (out / n).read_bytes() == (C3_DECK / n).read_bytes()
    bad = tmp_path / 'i5'
    assert TM.main(['baseline', 'generate', '--kind', 'i5', '--deck', str(C3_DECK),
                    '--out-dir', str(bad)]) == 2
    assert 'deck c3 takes --kind i6 only' in capsys.readouterr().err and not bad.exists()
    c2 = tmp_path / 'c2i5'
    assert TM.main(['baseline', 'generate', '--kind', 'i5', '--deck', str(C2_DECK),
                    '--out-dir', str(c2)]) == 0
    assert TM.DECK_LABEL not in json.loads((c2 / TM.SPEC_JSON).read_text())


I6_RATES = (10904.0, 6192.56)     # c2's P1 I6 rates on tnas (the default --rates-from)


def _i6_projection(budget, rates=I6_RATES) -> float:
    n_in = budget['particles'] * budget['inactive']
    n_act = budget['particles'] * (budget['batches'] - budget['inactive'])
    return n_in / rates[0] + n_act / rates[1]


def _baseline_spec_dir(d: Path, label='c3') -> Path:
    d.mkdir(parents=True)
    for n in TM.P.RUN_INPUTS:
        (d / n).write_text(f'<{n.split(".")[0]}/>\n')
    s = {'kind': TM.KIND_SPEC, 'phase': TM.PHASE, 'run_kind': 'i6', 'of_record': True,
         'budget': dict(TM.BUDGETS['i6']), 'expected_build': FAKE_PINS,
         'inputs_sha256': {n: sha256(d / n) for n in TM.P.RUN_INPUTS}}
    if label == 'c3':
        _label_c3(s)
    write_json(d / TM.SPEC_JSON, s)
    return d


def _rates_dir(d: Path, rates=I6_RATES) -> Path:
    d.mkdir(parents=True)
    (d / TM.B.RUN_LOG).write_text(f' Calculation Rate (inactive)   =  {rates[0]} particles/second\n'
                                  f' Calculation Rate (active)     =  {rates[1]} particles/second\n')
    write_json(d / TM.B.RUN_INFO, {'returncode': 0, 'wall_time_s': 4155.0, 'host': 'tnas',
                                   'statepoints_sha256': {}})
    (d / 'statepoint.150.h5').write_bytes(b'')
    return d


def _baseline_run(tmp, mp, *, label='c3', extra_s=0.0, cap=None, gate=None, rates=None):
    run = _baseline_spec_dir(tmp / 'run', label)
    calls = []
    mp.setenv('OPENBLAS_NUM_THREADS', '12')
    mp.setattr(TM.C, 'prerun_check', lambda rd, b, e: (
        {'path': '/opt/fake/openmc'}, {'pass': True, 'cross_sections': {'path': '/x.xml'}}))
    mp.setattr(TM, 'preflight', lambda *a, **k: {'pass': True, 'ci_job': False})
    mp.setattr(TM, 'data_files_hash', lambda *a: {'files_sha256': {}})
    mp.setattr(TM.B, 'run', lambda *a, **k: calls.append(a))
    argv = ['baseline', 'run', '--run-dir', str(run), '--openmc-binary', '/opt/fake/openmc',
            '--preflight-wait-s', '0', '--prior-wall-extra-s', repr(extra_s)]
    if cap is not None:
        argv += ['--cap-s', repr(cap)]
    if label == 'c3':
        argv += ['--gate-i5', str(gate or _i5_readings(tmp, mp)), '--rates-from',
                 str(rates or _rates_dir(tmp / 'rates'))]
    else:                              # c2: the P1 I5 run directory (rates and k)
        i5 = _rates_dir(tmp / 'i5')
        (i5 / 'statepoint.250.h5').write_bytes(b'')
        mp.setattr(TM.C, 'statepoint_values', lambda p: {'k_combined': [0.9913, 1.5e-4]})
        argv += ['--gate-i5', str(i5)]
    rc = TM.main(argv)
    extra = (json.loads((run / TM.RUN_EXTRA).read_text()) if (run / TM.RUN_EXTRA).is_file()
             else None)
    refused = sorted(run.glob('refused-*.json'))
    return rc, calls, extra, refused


def test_c3_i6_gate_cap_is_two_hours_by_default(tmp_path, monkeypatch, capsys):
    """M27, Q67: the c3 I6 projection (I6's inactive histories at the
    inactive rate plus its active histories at the active rate of
    --rates-from) plus the tnas wall so far is judged against 2 h by default:
    3000 s before it (total 7146.8 s) starts the run, 3100 s (7246.8 s) does
    not (exit 3, a refusal record, no run) unless --cap-s 18000; the run
    extra carries deck_label 'c3' and the gate."""
    proj = _i6_projection(TM.BUDGETS['i6'])
    assert abs(proj - 4146.8) < 0.1 and TM.C3_TNAS_CAP_S == 7200.0
    rc, calls, extra, refused = _baseline_run(tmp_path / 'a', monkeypatch, extra_s=3000.0)
    assert rc == 0 and len(calls) == 1 and refused == [], capsys.readouterr().err
    g = extra['pre_i6_gate']
    assert g['cap_s'] == 7200.0 and abs(g['i6_projection_s'] - proj) <= 1e-9 * proj
    assert abs(g['projected_total_s'] - (proj + 3000.0)) <= 1e-9 * proj and g['pass'] is True
    assert extra[TM.DECK_LABEL] == 'c3'
    rc, calls, extra, refused = _baseline_run(tmp_path / 'b', monkeypatch, extra_s=3100.0)
    assert rc == 3 and calls == [] and extra is None and len(refused) == 1
    assert json.loads(refused[0].read_text())['pre_i6_gate']['pass'] is False
    rc, calls, _, _ = _baseline_run(tmp_path / 'c', monkeypatch, extra_s=3100.0, cap=18000.0)
    assert rc == 0 and len(calls) == 1
    capsys.readouterr()


def test_c2_i6_gate_cap_stays_five_hours(tmp_path, monkeypatch, capsys):
    """D3: c2's I6 gate keeps P1's default cap of 5 h (the same total of
    7246.8 s starts the run) and its run extra has no label."""
    rc, calls, extra, refused = _baseline_run(tmp_path, monkeypatch, label='c2', extra_s=3100.0)
    assert rc == 0 and len(calls) == 1 and refused == [], capsys.readouterr().err
    assert extra['pre_i6_gate']['cap_s'] == TM.OWNER_CAP_S == 18000.0
    assert TM.DECK_LABEL not in extra


@pytest.mark.parametrize('case', ['a lost particle in I5', '|k - 1| > 0.05 in I5'])
def test_c3_i6_gate_i5_stops(tmp_path, monkeypatch, capsys, case):
    """The c3 I6 is not started on an I5 stop of c3's I5 (Sa's salt-baseline
    readings): a lost particle or |k - 1| above 0.05 (exit 3, no run)."""
    kw = {'lost': 1} if case.startswith('a lost') else {'k': (1.0600001, 1.7e-4)}
    gate = _i5_readings(tmp_path, monkeypatch, **kw)
    rc, calls, extra, refused = _baseline_run(tmp_path, monkeypatch, gate=gate)
    assert rc == 3 and calls == [] and len(refused) == 1, capsys.readouterr().err
    g = json.loads(refused[0].read_text())['pre_i6_gate']
    assert g['i5']['stop_i' if 'lost' in kw else 'stop_ii'] is True


def _record_c3(tmp, mp, *, i6=None, intake_label='c3', extra=(), wall=4155.0, i5_arg=False,
               deck_set=('c0', 'c1', 'c2', 'c3')):
    i5 = _i5_readings(tmp, mp)
    run6 = _baseline_spec_dir(tmp / 'i6')
    vals = {'k_combined': [1.01650, 2.0e-4], 'returncode': 0, 'pins': {'pass': True},
            'lost_particles': 0, 'spec': {'of_record': True},
            'data_files': {'files_sha256': {'U235': 'u'}}, 'wall_time_s': wall,
            'log': {'rates_particles_per_s': {'inactive': 10904.0, 'active': 6192.56}},
            'peak_rss_bytes': 1e9, 'pre_i6_gate': {'pass': True}}
    vals.update(i6 or {})
    mp.setattr(TM, '_run_values', lambda run_dir, pins: dict(vals))
    _stub_build_record(mp)
    intake = tmp / 'intake'
    intake.mkdir()
    decks = {k: v for k, v in {'c0': C0_DECK, 'c1': C1_DECK, 'c2': C2_DECK,
                               'c3': C3_DECK}.items() if k in deck_set}
    rec = {'kind': TM.KIND_INTAKE, 'pass': True,
           'I1': {'decks': {k: {'path': str(v)} for k, v in decks.items()},
                  'decks_sha256_before': {k: {n: sha256(v / n) for n in DECK_FILES}
                                          for k, v in decks.items()}},
           'I2': {'data_files_sha256': {'U235': 'u'}}}
    if intake_label == 'c3':
        rec[TM.DECK_LABEL] = 'c3'
    write_json(intake / TM.INTAKE_JSON, rec)
    out = tmp / 'out'
    argv = ['baseline', 'record', '--intake', str(intake), '--i5-readings', str(i5), '--i6',
            str(run6), '--out-dir', str(out), *extra]
    if i5_arg:
        argv += ['--i5', str(tmp / 'i5dir')]
    rc = TM.main(argv)
    p = out / TM.BASELINE_JSON
    return rc, (json.loads(p.read_text()) if p.is_file() else None), out


def test_baseline_record_of_c3(tmp_path, monkeypatch, capsys):
    """The c3 baseline record (card C4 (6)): I1 after on c0-c3, I5 = the
    readings (named by sha256), I6's k_p and 1 - k_p/k with k the I5's
    (this module's arithmetic), deck_label 'c3' on record and manifest; it
    passes (exit 0) and load_c3_baseline_record reads it."""
    rc, rec, out = _record_c3(tmp_path, monkeypatch)
    assert rc == 0, capsys.readouterr().err
    assert rec[TM.DECK_LABEL] == 'c3' and rec['phase'] == TM.PHASE_P12 and rec['pass'] is True
    assert rec['I1_after']['pass'] is True and rec['I1_after']['decks'] == ['c0', 'c1', 'c2', 'c3']
    k, sk = 1.0233840, 1.71e-4
    kp, skp = 1.01650, 2.0e-4
    assert abs(rec['I6']['beta_prompt_method'] - (1 - kp / k)) <= 1e-15
    sd = (kp / k) * math.sqrt((skp / kp) ** 2 + (sk / k) ** 2)
    assert abs(rec['I6']['beta_prompt_method_sd'] - sd) <= 1e-15
    assert rec['I5']['reference']['run_record_sha256'] == 'r' * 64
    assert rec['I7']['cap_s'] == 7200.0
    man = json.loads((out / 'manifest.json').read_text())
    assert man[TM.DECK_LABEL] == 'c3' and man['pass'] is True
    assert TM.load_c3_baseline_record(out)['record']['I6']['k_p'] == [kp, skp]


@pytest.mark.parametrize('case,rc_want', [('a lost particle in I6', 1), ('I6 not of record', 1),
                                          ('tnas wall over 2 h', 1), ('--i5 given', 2),
                                          ('an intake of c2', 2)])
def test_baseline_record_of_c3_failures(tmp_path, monkeypatch, capsys, case, rc_want):
    """M28: a lost particle in I6, an I6 not of record and a tnas wall above
    the 2 h cap fail the c3 baseline record (exit 1, record written, pass
    false); --i5 (c2's I5 run) and an intake not of deck c3 are refused
    (exit 2)."""
    kw = {'a lost particle in I6': {'i6': {'lost_particles': 1}},
          'I6 not of record': {'i6': {'spec': {'of_record': False}}},
          'tnas wall over 2 h': {'wall': 7300.0},
          '--i5 given': {'i5_arg': True},
          'an intake of c2': {'intake_label': None}}[case]
    rc, rec, _ = _record_c3(tmp_path, monkeypatch, **kw)
    capsys.readouterr()
    assert rc == rc_want, case
    if rc_want == 1:
        assert rec['pass'] is False
        if case == 'a lost particle in I6':
            assert rec['I6']['pass'] is False and rec['stops']['I6_lost'] is True
        if case == 'tnas wall over 2 h':
            assert rec['stops']['tnas_over_cap'] is True
    else:
        assert rec is None


# ================================================================ 8. intake (D6)

def _p0_dir(tmp: Path, mp) -> Path:
    """A synthetic P0 c2 record directory, its pins patched into the tool."""
    p0 = tmp / 'p0'
    (p0 / 'check-c2-r2').mkdir(parents=True)
    pins = {n: sha256(C2_DECK / n) for n in DECK_FILES}
    write_json(p0 / 'corrections.json', {'variant': 'c2', 'c2': {'sha256': pins},
                                         'c0': {'sha256': {n: sha256(C0_DECK / n)
                                                           for n in DECK_FILES}}})
    write_json(p0 / 'check-c2-r2' / 'check.json', {
        'variant': 'c2', 'c1_sha256': pins, 'verdicts': {'DK5': True},
        'DK5': {'pass': True, 'n_points': 200000, 'seed': 20261012,
                'a_c1_no_overlap_no_hole': {'pass': True, 'overlaps': [], 'holes': {}}}})
    p = dict(TM.P0_RECORDS)
    p['corrections'] = ('corrections.json', sha256(p0 / 'corrections.json'))
    p['check'] = ('check-c2-r2/check.json', sha256(p0 / 'check-c2-r2' / 'check.json'))
    mp.setattr(TM, 'P0_RECORDS', p)
    return p0


def _p12a_salt_name() -> str:
    """The name of I3's salt check of deck c3 (P12a): the function i3_geometry calls in
    the else-branch of its salt choice (salt_equal_c0 for c2), read from its source, so
    that the tests follow a rename (REV-129c9fb-01: P12a's check shadowed P11c's
    salt_c3)."""
    import ast
    import inspect
    import textwrap
    tree = ast.parse(textwrap.dedent(inspect.getsource(TM.i3_geometry)))
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id == 'salt'
                                                 for x in node.targets)
                and isinstance(node.value, ast.IfExp)):
            branches = (node.value.body, node.value.orelse)
            names = [b.func.id for b in branches if isinstance(b, ast.Call)
                     and isinstance(b.func, ast.Name)]
            other = [n for n in names if n != 'salt_equal_c0']
            assert len(names) == 2 and 'salt_equal_c0' in names and len(other) == 1, names
            return other[0]
    raise AssertionError('i3_geometry has no salt = (... if ... else ...) choice')


def test_c3_deck_salt_check_on_the_decks():
    """D6, I3's salt check of c3: c3's materials differ from c2's in
    materials 11 and 32 exactly, both at 922.039 K; pass. c2 against itself
    and c1's materials fail it; c0's (no material 32) is refused."""
    r = TM.c3_deck_salt_check(C3_DECK / 'materials.xml', C2_DECK / 'materials.xml')
    assert r['pass'] is True and r['materials_differing_from_c2'] == [11, 32]
    assert r['materials_sha256'] == C3_PINS['materials.xml'] and r['c2_materials_at_pin'] is True
    assert r['temperatures'] == {'11': {'c3': '922.039', 'c2': '922.039'},
                                 '32': {'c3': '922.039', 'c2': '922.039'}}
    assert 'U235' in r['nuclides']['11']
    assert TM.c3_deck_salt_check(C2_DECK / 'materials.xml', C2_DECK / 'materials.xml')['pass'] is False
    with pytest.raises(ValueError, match='no material 32'):       # c0 has no basket mixture
        TM.c3_deck_salt_check(C0_DECK / 'materials.xml', C2_DECK / 'materials.xml')
    assert TM.c3_deck_salt_check(C1_DECK / 'materials.xml', C2_DECK / 'materials.xml')['pass'] is False


@pytest.mark.parametrize('edit', ['a third material', 'material 32 at 300 K',
                                  'material 11 at 300 K in both'])
def test_c3_deck_salt_check_refuses_other_changes(tmp_path, edit):
    """M29: a third differing material (INOR-8, material 16), material 32
    at another temperature, or 11 at a temperature other than 922.039 K in
    both decks fail the c3 salt check."""
    a = tmp_path / 'c3.xml'
    b = tmp_path / 'c2.xml'
    a.write_text((C3_DECK / 'materials.xml').read_text())
    b.write_text((C2_DECK / 'materials.xml').read_text())
    if edit == 'a third material':
        a.write_text(DK._edit_block(a.read_text(), DK.INOR8, lambda blk: blk.replace(
            'value="8.7745"', 'value="8.7746"')))
    elif edit == 'material 32 at 300 K':
        a.write_text(DK._edit_block(a.read_text(), 32, lambda blk: blk.replace(
            'temperature="922.039"', 'temperature="300"', 1)))
    else:
        for p in (a, b):
            p.write_text(DK._edit_block(p.read_text(), 11, lambda blk: blk.replace(
                'temperature="922.039"', 'temperature="300"', 1)))
    assert a.read_text() != (C3_DECK / 'materials.xml').read_text() or edit.endswith('both')
    r = TM.c3_deck_salt_check(a, b)
    assert r['pass'] is False, (edit, r)


@needs_openmc
def test_i3_geometry_c2_never_takes_the_c3_salt_check(tmp_path, monkeypatch):
    """The shadowed-label defect (D6): i3_geometry on c2 (the default
    deck_of) judges the salt by salt_equal_c0 and never calls c3_deck_salt_check, after
    its loop over the lattice positions; on c3 the reverse. Both pass on the
    committed decks (I3 of c2 unchanged, I3 of c3 with DK5 by the geometry's
    equality to c2's)."""
    p0 = _p0_dir(tmp_path, monkeypatch)
    calls = []
    c3_name = _p12a_salt_name()
    for name in ('salt_equal_c0', c3_name):
        orig = getattr(TM, name)

        def wrap(*a, _o=orig, _n=name, **k):
            calls.append(_n)
            return _o(*a, **k)
        monkeypatch.setattr(TM, name, wrap)
    r2 = TM.i3_geometry(C2_DECK, C0_DECK, p0)
    assert calls == ['salt_equal_c0'] and r2['pass'] is True and r2['stop'] is False
    assert 'materials_differing_from_c2' not in r2['salt']
    assert 'geometry_equal_c2' not in r2['dk5_c2']
    calls.clear()
    r3 = TM.i3_geometry(C3_DECK, C0_DECK, p0, deck_of='c3', c2_dir=C2_DECK)
    assert calls == [c3_name] and r3['pass'] is True and r3['stop'] is False
    assert r3['salt']['materials_differing_from_c2'] == [11, 32]
    assert r3['dk5_c2']['geometry_equal_c2'] is True


@needs_openmc
def test_intake_of_c2_never_takes_the_c3_path(tmp_path, monkeypatch, capsys):
    """intake --deck reactors/MSRE-OpenMC_c2 (I2 stubbed): I3 is c2's (the salt
    against c0, no c3 salt check), the record has no deck_label; exit 0."""
    p0 = _p0_dir(tmp_path, monkeypatch)
    monkeypatch.setattr(TM, 'i2_data', lambda *a, **k: {'pass': True, 'stop': False})
    monkeypatch.setattr(TM, _p12a_salt_name(),
                        lambda *a, **k: pytest.fail('c3 salt check on c2'))
    monkeypatch.setattr(TM, 'p0_record', lambda which, d: {'equal': True})
    monkeypatch.setattr(TM, 'i1_provenance', lambda decks, p: {
        'pass': True, 'decks_sha256_before': TM.decks_sha256(decks)})
    out = tmp_path / 'out'
    rc = TM.main(['intake', '--deck', str(C2_DECK), '--c0', str(C0_DECK), '--c1', str(C1_DECK),
                  '--p0-dir', str(p0), '--out-dir', str(out)])
    assert rc == 0, capsys.readouterr().err
    rec = json.loads((out / TM.INTAKE_JSON).read_text())
    assert TM.DECK_LABEL not in rec and 'temperature_ok' in rec['I3']['salt']


@needs_openmc
def test_intake_of_c3(sa_variant, tmp_path, monkeypatch, capsys):
    """intake --deck reactors/MSRE-OpenMC_c3 (I2 stubbed; I1 and I3 real): I1
    names c3, c0, c1, c2, the c2-sa recipe record (its deck sha256 c3's) and
    the deck commit (git); I3's salt check is c3's; the record and the
    manifest carry deck_label 'c3'; exit 0 in a git checkout holding the
    deck commit."""
    p0 = _p0_dir(tmp_path, monkeypatch)
    monkeypatch.setattr(TM, 'i2_data', lambda *a, **k: {'pass': True, 'stop': False})
    out = tmp_path / 'out'
    rc = TM.main(['intake', '--deck', str(C3_DECK), '--c0', str(C0_DECK), '--c1', str(C1_DECK),
                  '--c2', str(C2_DECK), '--p0-dir', str(p0), '--variant-record',
                  str(sa_variant['record']), '--out-dir', str(out)])
    err = capsys.readouterr().err
    rec = json.loads((out / TM.INTAKE_JSON).read_text())
    man = json.loads((out / 'manifest.json').read_text())
    assert rec[TM.DECK_LABEL] == 'c3' and man[TM.DECK_LABEL] == 'c3'
    assert rec['I1']['recipe']['pass'] is True and rec['I1']['recipe']['variant'] == 'c2-sa'
    assert set(rec['I1']['decks']) == {'c0', 'c1', 'c2', 'c3'}
    assert rec['I3']['salt']['materials_differing_from_c2'] == [11, 32]
    assert rec['I3']['pass'] is True
    if not _deck_commit_here():
        pytest.skip('not a git checkout holding the deck commit (I1 needs it)')
    assert rc == 0 and rec['pass'] is True and rec['I1']['deck_commit']['pass'] is True, err


def test_intake_of_record_of_c3():
    """D6 on the record (skips without it): the intake of record of c3
    (p12a-r1, sha256 57db8f26...) passes I1-I3 with deck_label 'c3', 78
    nuclides and 2 S(a,b) tables in the library of record, materials 11 and
    32 the only ones differing from c2, the deck commit naming the five c3
    blobs, the recipe the pinned c2-sa record."""
    base = _need_runs('tfm_msre/2026-11-23/p12a-r1/intake/intake.json')
    p = base / 'tfm_msre' / '2026-11-23' / 'p12a-r1' / 'intake' / 'intake.json'
    assert sha256(p).startswith('57db8f26')
    r = json.loads(p.read_text())
    assert r[TM.DECK_LABEL] == 'c3' and r['pass'] is True
    assert r['verdicts'] == {'I1': True, 'I2': True, 'I3': True}
    assert r['stops'] == {'I2': False, 'I3_salt': False}
    assert r['I2']['n_distinct_nuclides'] == 78 and len(r['I2']['sab_tables']) == 2
    assert r['I3']['salt']['materials_differing_from_c2'] == [11, 32]
    assert r['I1']['deck_commit']['commit'] == TM.DECK_COMMITS['c3']
    assert r['I1']['deck_commit']['tree_blobs'] == TM.DECK_BLOBS['c3']
    assert r['I1']['recipe']['record']['sha256'] == SA_RECORD_SHA256
    assert r['I1']['decks_sha256_before']['c3'] == C3_PINS


# ================================================================ 9. the XB1 run of c3 (REV-129c9fb-03)

def test_c3_xb1_run_takes_the_readings_values(tmp_path, monkeypatch):
    """_c3_xb1_run: Sa's salt-baseline run directory is accepted when its spec's deck files
    are c3's and its spec and run record are the ones c3's pinned I5 readings name; the
    values (k and sd, IFP beta and Lambda with their first-order sd) are the readings', so
    no statepoint is read. Refused: a spec on c2's bytes, a spec or run record the readings
    do not name (F4, F5), a statepoint beside them that is not the named one (F6)."""
    d = _xb1_dir(tmp_path)
    names = {'spec_sha256': sha256(d / TM.EIGEN_SPEC_JSON),
             'run_record_sha256': sha256(d / TM.EIGEN_RUN_JSON), 'statepoint_sha256': 's' * 64}
    r5 = _i5_readings(tmp_path, monkeypatch, k=(1.0231, 1.6e-4), names=names)
    v = TM._c3_xb1_run(d, r5)
    assert v['k_combined'] == [1.0231, 1.6e-4] and v['beta_eff'] == 0.006930
    assert v['ifp_sd_first_order'] == {'beta_eff': 4.7e-5, 'lambda_eff_s': 2.1e-7}
    assert (v['spec_sha256'], v['run_record_sha256']) == (names['spec_sha256'],
                                                         names['run_record_sha256'])
    assert v['variant'] == 'c2-sa' and v['pass'] is True
    sp = d / 'statepoint.250.h5'
    sp.write_bytes(b'not the named statepoint')
    with pytest.raises(ValueError, match='statepoint'):
        TM._c3_xb1_run(d, r5)
    sp.unlink()
    spec = d / TM.EIGEN_SPEC_JSON
    good = spec.read_text()
    spec.write_text(good + ' ')                   # still c3's deck files, another spec
    with pytest.raises(ValueError, match='are not the salt-baseline'):
        TM._c3_xb1_run(d, r5)
    spec.write_text(good)
    assert TM._c3_xb1_run(d, r5)['spec_sha256'] == names['spec_sha256']
    rr = d / TM.EIGEN_RUN_JSON
    rr.write_text(rr.read_text() + ' ')
    with pytest.raises(ValueError, match='are not the salt-baseline'):
        TM._c3_xb1_run(d, r5)
    c2 = _xb1_dir(tmp_path / 'c2', TM.DECK_PINS['c2'])
    with pytest.raises(ValueError, match='a salt-baseline of another deck'):
        TM._c3_xb1_run(c2, r5)


# ================================================================ 10. regressions (REV-8c80a13-01)

def _top_level_bindings(path: Path) -> dict:
    """{name: count} of the top-level def, class and plain-name assignments of a module."""
    import ast
    from collections import Counter
    c = Counter()
    for n in ast.parse(path.read_text()).body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            c[n.name] += 1
        elif isinstance(n, ast.Assign):
            for tg in n.targets:
                for x in ([tg] if isinstance(tg, ast.Name) else getattr(tg, 'elts', [])):
                    if isinstance(x, ast.Name):
                        c[x.id] += 1
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            c[n.target.id] += 1
    return dict(c)


@pytest.mark.parametrize('rel,allowed', [('tools/tfm_msre.py', {'TOOL_SHA256'}),
                                         ('scripts/msre_deck_c1.py', set())])
def test_no_top_level_name_is_bound_twice(rel, allowed):
    """REV-129c9fb-01: P12a's I3 salt check was a second top-level `def salt_c3`, which
    shadowed P11c's control C3 of `salt evaluate impact`. No top-level name of the tool or
    the generator is bound twice, except master's two TOOL_SHA256 assignments."""
    twice = {k for k, v in _top_level_bindings(ROOT / rel).items() if v > 1}
    assert twice == allowed


def test_p11c_salt_c3_is_p11cs_control():
    """REV-129c9fb-01: TM.salt_c3 is P11c's control C3 of one reduced case (one argument,
    the case), evaluated here on a synthetic case: F0 = max |k_flow/k_static - 1| of
    flow_off, F1 the largest conservation defect, the largest backward error, each against
    SALT_C3's limit; the P12a salt check is another function."""
    import inspect
    assert list(inspect.signature(TM.salt_c3).parameters) == ['case']
    assert _p12a_salt_name() == 'c3_deck_salt_check'          # i3_geometry's c3 branch
    suf = TM.SALT_LABEL_SUFFIX[TM.SALT_KEPT_VARIANT]
    kf = np.array([1.0123, 1.0124])
    ks = kf * (1.0 + np.array([2e-14, -5e-14]))
    case = {'variant': 'S0', 'manifest': {'verification_passed': True},
            'arrays': {'flow_k_flow' + suf: kf, 'flow_k_static' + suf: ks,
                       'flow_conservation_max_abs_defect': np.array([3e-15, 4e-15]),
                       'backward_error': np.array([1e-16, 2e-16])}}
    r = TM.salt_c3(case)
    f0 = float(np.max(np.abs(kf / ks - 1.0)))
    assert r['F0']['value'] == f0 and r['F0']['pass'] is True
    assert r['F1']['value'] == 4e-15 and r['backward_error']['value'] == 2e-16
    assert r['pass'] is True
    case['arrays']['backward_error'] = np.array([2e-12])
    assert TM.salt_c3(case)['pass'] is False


@needs_h5py
def test_p10a_rerun_guard_leaves_rb1_its_judgment(tmp_path, monkeypatch, capsys):
    """REV-129c9fb-02: the c2 path of `time-kernels banks --rerun` is master's: P10a's
    rerun run directories (their spec without phase) pool with RB1-RB4 passing (exit 0);
    an edited spec there is an RB1 failure with the record written (exit 1, a stop for
    the owner), not a refusal before the record; only a spec labelled c3 is refused
    (exit 2)."""
    w = P10AT.Banks(tmp_path, monkeypatch)
    out = tmp_path / 'ok'
    assert w.run(out) == 0, capsys.readouterr().err
    assert json.loads((out / TM.TK_BANKS_JSON).read_text())['checks']['RB1'] is True
    sp = tmp_path / 'runs' / 'bank_seed3' / TM.RB1_SPEC
    s = json.loads(sp.read_text())
    write_json(sp, dict(s, seed=99))
    out = tmp_path / 'edited'
    assert w.run(out) == 1, capsys.readouterr().err
    rec = json.loads((out / TM.TK_BANKS_JSON).read_text())
    assert rec['checks']['RB1'] is False
    assert [p['seed'] for p in rec['per_seed'] if not p['RB1']['pass']] == [3]
    write_json(sp, _label_c3(dict(s)))
    out = tmp_path / 'c3'
    assert w.run(out) == 2
    assert 'c3' in capsys.readouterr().err and not out.exists()


@needs_h5py
def test_tk_banks_c3_of_record_needs_the_bank_record_of_record(tmp_path, monkeypatch, capsys):
    """V6: at --site necluster (site stubbed) the c3 time-kernel bank record is of record
    only when RB1-RB4 pass AND the c3 delayed-born bank record is of record: from a bank
    record written at --site local (not of record) it is not; from one written at necluster
    with five runs of record it is."""
    w = C3Runs(tmp_path, monkeypatch)
    local = w.dc_banks('dc_local')
    nec = {'site': 'necluster', 'site_label': 'necluster worker 1', 'worker_index': 1,
           'env_record': None}
    monkeypatch.setattr(TM, '_dc_site', lambda args, local_ok: dict(nec))
    tree = ('--tree-commit', 'f' * 40, '--tree-archive-sha256', 'a' * 64)
    argv = ['delayed-columns', 'banks', '--out-dir', str(tmp_path / 'dc_nec'), '--site',
            'necluster', *tree]
    for s in SEEDS5:
        argv += ['--bank', str(s), str(w.dirs[s] / 'statepoint.150.h5'), w.pins[s]]
    assert TM.main(argv) == 0, capsys.readouterr().err
    d = tmp_path / 'dc_nec'
    assert json.loads((d / TM.BANK_JSON).read_text())['of_record'] is True
    nec_bank = (d, sha256(d / TM.BANK_JSON))
    for bank, want in ((local, False), (nec_bank, True)):
        out = tmp_path / f'tk_{want}'
        argv = ['time-kernels', 'banks', '--out-dir', str(out), '--site', 'necluster', *tree,
                '--dc-banks', str(bank[0]), '--dc-banks-sha256', bank[1]]
        for s in SEEDS5:
            argv += ['--run', str(s), str(w.dirs[s])]
        assert TM.main(argv) == 0, capsys.readouterr().err
        rec = json.loads((out / TM.TK_BANKS_JSON).read_text())
        assert all(rec['checks'].values()) and rec['of_record'] is want, want
        assert rec['dc_bank_record']['of_record'] is want


@pytest.mark.parametrize('deck_set', [('c0', 'c1', 'c2'), ('c0', 'c2', 'c3'),
                                      ('c0', 'c1', 'c2', 'c3')])
def test_baseline_record_of_c3_needs_the_four_decks(tmp_path, monkeypatch, capsys, deck_set):
    """V22: I1 after of the c3 baseline record passes only on the four decks c0-c3 of an
    intake of c3; an intake naming three decks (c3 or c1 missing) fails I1 after and the
    record (exit 1, pass false), with every deck present it passes (exit 0)."""
    rc, rec, _ = _record_c3(tmp_path, monkeypatch, deck_set=deck_set)
    capsys.readouterr()
    full = len(deck_set) == 4
    assert rc == (0 if full else 1)
    assert rec['I1_after']['equal'] is True and rec['I1_after']['pins_equal'] is True
    assert rec['I1_after']['pass'] is full and rec['pass'] is full
    assert rec['I1_after']['decks'] == sorted(deck_set)


def test_c3_xb1_run_on_the_records():
    """REV-129c9fb-03 on the records (skips without them): Sa's salt-baseline run directory
    on owl (spec 9bf488b3..., run record 19421da8..., no statepoint) with the pinned I5
    readings (03816190...) is XB1's reference: its spec and run record are the ones the
    readings name, the values the readings' (k = 1.023384 +- 0.000171, card G2)."""
    base = _need_runs('msre-p11b-r1-c2-sa-baseline/msre_eigen_spec.json',
                      'msre-p11b-r1-c2-sa-checks/salt_baseline/salt_baseline.json')
    rd = base / 'msre-p11b-r1-c2-sa-baseline'
    assert sha256(rd / TM.EIGEN_SPEC_JSON) == TM.C3_I5_PINS['spec_sha256']
    assert sha256(rd / TM.EIGEN_RUN_JSON) == TM.C3_I5_PINS['run_record_sha256']
    assert TM.C3_I5_PINS['spec_sha256'].startswith('9bf488b3')
    assert TM.C3_I5_PINS['run_record_sha256'].startswith('19421da8')
    assert TM.C3_I5_PINS['readings_sha256'].startswith('03816190')
    v = TM._c3_xb1_run(rd, base / 'msre-p11b-r1-c2-sa-checks' / 'salt_baseline')
    assert (round(v['k_combined'][0], 6), round(v['k_combined'][1], 6)) == SA_I5['k']
    assert v['spec_sha256'] == TM.C3_I5_PINS['spec_sha256'] and v['variant'] == 'c2-sa'
