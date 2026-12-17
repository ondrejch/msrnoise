"""TFM-C P7b4: the build-of-record tooling of ``tools/tfm_c.py`` (the
birth-inheritance opt-in, the build pins, the version-2 CE kernel, the
neutrality runs N0/N1, the eigenvalue rerun wrapper, the exporter control X0,
the N2 array classification, the N3 convention rule) and the build-link
record of ``msrnoise.tfm.validate`` (kind ``tfm_c build link``).

Card TASK-20261002-02, section P7b4 and its addendum of 2026-10-09 (which
governs where the two differ), with the owner's post-results N2 decision of
2026-10-09: the three global-tally std arrays ``k_combined_std``,
``decay_rate_std`` and ``delayed_nu_fission_global_std`` move from class E to
class R (recorded) in both arms; nothing else changes. Every expected value
is derived here from the card, never read from the code under test:

* **One-element rule (D1, D2, D3).** The final settings.xml is the source
  plus exactly one added line ``<secondary_birth_inheritance>X</...>``, X
  ``true`` or ``false`` in lower case, a direct child of ``<settings>`` with
  no attribute. The expected bytes are built here by inserting that line
  before ``</settings>``; the text rule and the tree rule are judged
  separately (a re-serialized, re-indented or attribute-reordered file, a
  wrong tag or value, a nested or attributed element, two elements).
* **Required flag and pins (D1).** ``--birth-inheritance`` has no default
  on any subcommand (argparse names it); the build record is pinned by
  sha256 and must print its branch_head; ``fixed-source run`` hashes what it
  executes: a fake OpenMC executable (a Python script printing a version and
  a commit) and a stubbed ``ldd`` (``tfm_provenance.libopenmc``) give the
  executable sha256, the printed commit and the libopenmc sha256; a spec of
  version 2 refuses each of the three that differs, a version-1 spec keeps
  the P7 rule (libopenmc and commit of the source exports; the executable is
  not judged). The wrappers' pre-run check adds OMP_NUM_THREADS = 12 and the
  library sha256; a refused pre-run check runs nothing.
* **Export attribute (D1).** ``fixed-source export`` of a version-2 run
  refuses a statepoint without ``secondary_birth_inheritance`` or with a
  value other than the spec's flag (HDF5 fixtures, h5py), and records the
  statepoint's value. The full export runs with the statepoint reader
  stubbed (``tools/tfm_b.py read_statepoint``, already tested) on synthetic
  raw tallies built here, so the 702cac3 code is exercised: the secondaries
  (n,2n) + 2 (n,3n) + 3 (n,4n), the per-time-bin statistics (formula and
  sign recomputed here), containment, the consistency z (the P2 definition
  recomputed here) and the no-kernel share against
  ``validate.bind_fixed_source`` on the same arrays; ``_ce_source_exports``
  refusals one by one.
* **R-BANK.** source_bank of 10000 sites with equal dtype descr (84 bytes,
  8 fields) and equal bytes; no ``birth_mesh_bin``. A bank that differs in
  one field only (each of the 8), the same bytes under another descr, 9999
  or 0 sites, a ``birth_mesh_bin`` dataset: refused.
* **Classes.** E = max|new - old| / max|old| (abs-max denominators; an
  all-negative and a mixed-sign reference), M = new >= old - 1e-12 max|old|
  (an equal array passes; a tiny element is judged against max|old|), the
  IFP time rule new >= old (1 - 1e-12), the N1 Lambda rule -1e-12 <= r <=
  1e-4 (QD2: r = -5e-13 passes, r = -1e-6 fails).
* **N2 classification.** An independent classifier of the addendum table
  (``_n2_mine``) judges every family on fixtures that target each rule: M0
  is E, not M (an increase fails); the on-vs-off born sums run over the born
  axis (MeshBorn; a dest shift fails, a born shift passes); the DGB rows sum
  over MeshBorn per born type (a born-type shift that keeps the double sum
  fails); the reclassification names exactly the three keys, in both arms,
  keeping the value and the original class E; every other std (mesh-tally,
  IFP, inverse velocity) stays E. ``classify`` (h5py) refuses an npz key
  outside the table, records the status-3 columns of each export from its
  own arrays and the reclassified values.
* **X0.** ``compare-exports`` reads 'bitwise' only for equal dtype, shape
  and bytes; a float32 copy or a 1-ulp change is 'E', a 1e-9 change
  'beyond'.
* **N3.** On synthetic TFM-B P3 exports (the P1 builders; five replicas with
  time moments scaled per seed) the convention record's K replicas and se
  are recomputed here with msrnoise.tfm (scalars: sd ddof 1 / sqrt 5; K: the
  complex se sqrt(sum_r |K_r - Kbar|^2 / (R (R - 1)))), the ratios
  |Delta|/se and the verdict re-derived: the rule judges the opt-in-on arm
  (Q5), and a P1 refusal of the on export makes it "rerun".
* **D2 wrapper** (openmc needed: the unchanged ``tfm_b_p3.py generate`` on
  the tracked TRIGA deck): regenerated inputs that differ from the
  reference run are refused; the spec's JSON diff (computed here) is exactly
  ``inputs_sha256.settings.xml`` and ``settings_opt_in``; the rewritten run
  directory passes ``tools/tfm_b.py _load_run_record``.
* **D3**: inputs copied byte for byte (a corrupted copy is refused), the
  element added under the one-element rule; ``none`` (the P3 build) adds
  nothing. ``neutrality run`` with the fake executable (which copies a
  synthetic statepoint template and writes the attribute from settings.xml):
  the attribute must be the flag, the binary at run time the pre-run one.
  N0 passes on a reproduced bank, k and three IFP scores and fails on the
  time numerator or one bank byte; the D3 manifest passes N1 and fails
  exactly the broken criterion (a Lambda decrease, a born-type shift of the
  born tally that keeps the double sum, k, one bank site); it carries what
  ``_neutrality_reference`` reads, and ``build-link`` over it writes a record
  only after ``load_build_link`` accepted it. The D2 wrapper record (export
  stubbed past ``_load_run_record``) holds the diffs, checks and sha256.
* **Build link (D5).** Synthetic records (neutrality manifest, convention
  record, version-2 kernels); each refusal by its own negative fixture
  (pin, build record sha256 and contents, neutrality pass, printed commit,
  libopenmc and executable, the clean-base reference, verdict "rerun",
  opt-in, kernel producer, kernel build record, kernel opt-in, kernel build,
  kernel missing or changed); ``load_gate_record`` dispatches both kinds;
  ``_compatibility`` links a version-2 kernel and TFM-B P3 replicas only
  with both the gates_v2 record and the build link.
* **Registry.** Version 2 of ('TFM-C P7', 'ce fixed-source kernel') opens
  only with build_record and a bool opt-in equal to the recorded statepoint
  attribute; a version-1 kernel shaped like p7-r1's R1 kernels opens and is
  refused by containment alone.
* **Real data** (skipped without ``00runs/``): the D3 manifest's clean-base
  reference and commit through ``_neutrality_reference``; the build record's
  pins; R-BANK of the N2 statepoints; N2 re-derived from the three exports
  with ``_n2_mine`` (the first record's six failures are exactly the three
  std arrays in both arms, the second record passes); N3 re-derived from the
  convention arrays; with ``MSRNOISE_P7B4_N3_FULL=1`` the K fields recomputed
  from the seven exports.

No transport. Tests that reach ``code_snapshot`` or the provenance git
helpers run with every ``GIT_*`` variable removed (``_no_git_env``).
"""
from __future__ import annotations

import copy
import difflib
import hashlib
import importlib.util
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from msrnoise import tfm
from msrnoise.tfm import readers
from msrnoise.tfm import validate
from msrnoise.tfm.layout import TFMDataError

from path_probe import readable, readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TC = _load('_tfm_c_for_p7b4', ROOT / 'tools' / 'tfm_c.py')
B = TC.B                      # tools/tfm_b.py (the module tfm_c imported)
P = TC.P                      # tools/tfm_provenance.py
# the P7b3 synthetic CE kernels and, through them, the P1 export builders
P7B3 = _load('_tfm_c_p7b3_helpers_for_p7b4', ROOT / 'tests' / 'test_tfm_c_p7b3.py')
P1 = P7B3.P1
P5 = P7B3.P5

# card / addendum literals (copied here, never read from the tool)
OPT_TAG = 'secondary_birth_inheritance'
BUILD_RECORD_SHA = '8356a9ceb36370baf816ef9d589ecc0d526c33aed5098b42837de424862a71e3'
CLEAN_BASE_SHA = 'd8c9a5398f3ef430636a2654b60f8d0be800e3ddb8e466470243fb4adc44b45e'
NEW_EXE = 'fedd2d93f81ab17b79a1f3cf2dab94e003f6dbdb9016fb9050e3118ff13d5912'
NEW_LIB = '5bf20918996cec2d819ef8dba996343482215219b6a3794c76f03ed36af786c0'
NEW_COMMIT = '407ddfefce3481d4d01a5942cf485b054f4d7978'
P3_EXE = 'c9cf7cfe23aafcb2fc6239b62135c3875842d469981c73d87fe7f4dea0490d44'
P3_LIB = 'd02cc69bd8b854b70ea50453c16c3afe92f01b2079c4afc120a29c41cf7724b7'
P3_COMMIT = '1f95c65b97d0fc14cfaf0b358ad8058e56f84bd8'
REPROV_SEED1_SP = 'a82e259246cce7d02d08a54a80ca30dacb63bfab38a27fe157225b8d0e95bf01'
# P3 neutrality born statepoint (00runs/tfm_b_p3/2026-10-02/neutrality, the D3 manifest's
# reference_born; the card's ea35cee7...)
BORN_SP = 'ea35cee7f91beff678404e9fcf6eec375b2997f962dc62bbc0a095f3df2152b1'
V2_KEY = ('TFM-C P7', 'ce fixed-source kernel', 2)
V1_KEY = ('TFM-C P7', 'ce fixed-source kernel', 1)
RECORDED_STD = {'k_combined_std', 'decay_rate_std', 'delayed_nu_fission_global_std'}
E_TOL = 1e-12
BANK_DTYPE = np.dtype([('r', [('x', '<f8'), ('y', '<f8'), ('z', '<f8')]),
                       ('u', [('x', '<f8'), ('y', '<f8'), ('z', '<f8')]),
                       ('E', '<f8'), ('time', '<f8'), ('wgt', '<f8'),
                       ('delayed_group', '<i4'), ('surf_id', '<i4'), ('particle', '<i4')])
assert BANK_DTYPE.itemsize == 84            # addendum G-4: 2 Position + 3 double + 3 int



def _real_root():
    """The repository root holding 00runs: this checkout, or the main
    worktree of a linked one (git rev-parse --git-common-dir, the P5/P6b
    rule; git runs without any GIT_* variable)."""
    cands = [ROOT]
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                           capture_output=True, text=True, timeout=30,
                           env={k: v for k, v in os.environ.items() if not k.startswith('GIT_')})
        if p.returncode == 0:
            common = Path(p.stdout.strip())
            cands.append((common if common.is_absolute() else ROOT / common).resolve().parent)
    except (OSError, subprocess.SubprocessError):
        pass
    for c in cands:
        if readable_file(c / '00runs' / 'tfm_c' / '2026-10-09' / 'p7b4-r1' / 'records'
                         / 'convention' / 'manifest.json'):
            return c
    return None


# the real-data roots (None: every real-data test skips before building a path; CI)
REAL = _real_root()
P7B4_R1 = None if REAL is None else REAL / '00runs' / 'tfm_c' / '2026-10-09' / 'p7b4-r1'
REAL_BUILD_RECORD = None if REAL is None else (REAL / '00runs' / 'tfm_c' / '2026-10-08'
                                               / 'p7b2-build' / 'build_record.json')
REPROV = None if REAL is None else REAL / '00runs' / 'tfm_b_p3' / '2026-10-02' / 'reprov'
P7_R1 = None if REAL is None else REAL / '00runs' / 'tfm_c' / '2026-10-06' / 'p7-r1'


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path) -> str:
    return sha_bytes(Path(path).read_bytes())


def write_json(path, obj) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1))
    return sha_file(path)


def read_json(path):
    return json.loads(Path(path).read_text())


@pytest.fixture(autouse=True)
def _no_git_env(monkeypatch):
    """Every GIT_* variable removed for the test (AGENTS.md, Validation
    Guidance): code_snapshot and the provenance helpers run git in process."""
    for key in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(key)


# =================================================================== D1-D3: the one-element rule

SRC = """<?xml version='1.0' encoding='UTF-8'?>
<settings>
  <run_mode>eigenvalue</run_mode>
  <particles>10000</particles>
  <batches>150</batches>
  <inactive>50</inactive>
  <source type="independent" strength="1.0" particle="neutron">
    <space type="box">
      <parameters>-20 -20 -20 20 20 20</parameters>
    </space>
  </source>
  <resonance_scattering>
    <enable>true</enable>
  </resonance_scattering>
</settings>
"""


def with_line(text: str, line: str) -> str:
    """text with ``line`` inserted as its own line before the closing
    </settings> (the expected final file, built here)."""
    head, tail = text.rsplit('</settings>', 1)
    return head + line + '\n</settings>' + tail


def opt_line(value: str, indent: str = '  ') -> str:
    return f'{indent}<{OPT_TAG}>{value}</{OPT_TAG}>'


@pytest.mark.parametrize('value', ['true', 'false'])
def test_opt_in_line_is_the_source_plus_one_root_child(value):
    """add_opt_in_line adds exactly the one line, at the indentation of the
    root's children, before </settings>; one_element_check passes both of
    its rules and records one insertion and no deletion."""
    final = TC.add_opt_in_line(SRC, value)
    want = with_line(SRC, opt_line(value))
    assert final == want
    ops = [op for op in difflib.SequenceMatcher(
        None, SRC.splitlines(True), final.splitlines(True), autojunk=False).get_opcodes()
        if op[0] != 'equal']
    assert len(ops) == 1 and ops[0][0] == 'insert'
    src_root, fin_root = ET.fromstring(SRC.encode()), ET.fromstring(final.encode())
    assert [c.tag for c in fin_root] == [c.tag for c in src_root] + [OPT_TAG]
    assert fin_root[-1].text == value and not fin_root[-1].attrib
    chk = TC.one_element_check(SRC.encode(), final.encode(), value)
    assert chk['pass'] and chk['text_rule']['pass'] and chk['tree_rule']['pass']
    assert chk['text_rule']['insertions'] == 1
    assert chk['text_rule']['deletions_or_replacements'] == 0
    assert chk['text_rule']['added_line'] == opt_line(value)
    assert chk['src_sha256'] == sha_bytes(SRC.encode())
    assert chk['final_sha256'] == sha_bytes(final.encode())


def test_opt_in_line_keeps_crlf_and_the_child_indentation():
    src = SRC.replace('\n', '\r\n').replace('\r\n  <', '\r\n\t<')
    final = TC.add_opt_in_line(src, 'true')
    assert final == src.replace('</settings>', f'\t<{OPT_TAG}>true</{OPT_TAG}>\r\n</settings>')
    assert TC.one_element_check(src.encode(), final.encode(), 'true')['pass']


@pytest.mark.parametrize('flag,value', [('on', 'true'), ('off', 'false')])
def test_write_opt_in_writes_exactly_the_one_line(tmp_path, flag, value):
    """write_opt_in writes the source plus the one line, byte for byte (an
    element written through the .venv openmc.Settings is dropped, and a
    re-serialized file is another file: MD1), and records both sha256."""
    src = tmp_path / 'src.xml'
    src.write_bytes(SRC.encode())
    dst = tmp_path / 'settings.xml'
    rec = TC.write_opt_in(dst, flag, src)
    want = with_line(SRC, opt_line(value)).encode()
    assert dst.read_bytes() == want
    assert src.read_bytes() == SRC.encode()
    assert rec['pass'] and rec['flag'] == flag and rec['value'] == value
    assert rec['src_sha256'] == sha_bytes(SRC.encode()) and rec['final_sha256'] == sha_bytes(want)
    # in place (default source = the file itself)
    inplace = tmp_path / 'inplace.xml'
    inplace.write_bytes(SRC.encode())
    TC.write_opt_in(inplace, flag)
    assert inplace.read_bytes() == want
    for bad in ('true', 'yes', None, 'none'):
        with pytest.raises(ValueError):
            TC.write_opt_in(tmp_path / 'x.xml', bad, src)


# (case id, final bytes, value given to the check, text rule, tree rule)
ONE_ELEMENT_REFUSALS = [
    # MD8: a re-serialized or reformatted file is not the source plus one line
    ('declaration_requoted', lambda: with_line(SRC.replace(
        "<?xml version='1.0' encoding='UTF-8'?>", '<?xml version="1.0" encoding="utf-8"?>'),
        opt_line('true')).encode(), 'true', False, True),
    ('reindented_line', lambda: with_line(SRC.replace('  <particles>', '    <particles>'),
                                          opt_line('true')).encode(), 'true', False, True),
    ('attribute_order', lambda: with_line(SRC.replace(
        'type="independent" strength="1.0"', 'strength="1.0" type="independent"'),
        opt_line('true')).encode(), 'true', False, True),
    ('blank_line_added', lambda: with_line(SRC, opt_line('true') + '\n').encode(), 'true',
     False, True),
    # MD20: the tag and the lower-case value
    ('misspelt_tag', lambda: with_line(SRC, '  <secondary_birth_inheritence>true'
                                       '</secondary_birth_inheritence>').encode(), 'true',
     False, False),
    # (the tree rule compares the text with the value given; the text rule
    # alone holds the value to lower-case true/false)
    ('value_True', lambda: with_line(SRC, opt_line('True')).encode(), 'True', False, True),
    ('value_1', lambda: with_line(SRC, opt_line('1')).encode(), '1', False, True),
    ('value_yes', lambda: with_line(SRC, opt_line('yes')).encode(), 'yes', False, True),
    ('text_True_checked_as_true', lambda: with_line(SRC, opt_line('True')).encode(), 'true',
     False, False),
    ('value_padded', lambda: with_line(SRC, f'  <{OPT_TAG}> true</{OPT_TAG}>').encode(), 'true',
     False, False),
    ('text_true_checked_as_false', lambda: with_line(SRC, opt_line('true')).encode(), 'false',
     False, False),
    # MD21: a root child, without attributes; exactly one
    ('nested_under_a_child', lambda: SRC.replace(
        '    <enable>true</enable>\n', f'    <enable>true</enable>\n{opt_line("true", "    ")}\n'
    ).encode(), 'true', True, False),
    ('with_an_attribute', lambda: with_line(SRC, f'  <{OPT_TAG} x="1">true</{OPT_TAG}>').encode(),
     'true', False, False),
    ('with_a_child', lambda: with_line(SRC, f'  <{OPT_TAG}>true<a/></{OPT_TAG}>').encode(),
     'true', False, False),
    ('two_elements', lambda: with_line(with_line(SRC, opt_line('true')), opt_line('true')).encode(),
     'true', False, False),
    ('element_added_and_a_line_removed', lambda: with_line(
        SRC.replace('  <inactive>50</inactive>\n', ''), opt_line('true')).encode(), 'true',
     False, False),
    ('nothing_added', lambda: SRC.encode(), 'true', False, False),
]


@pytest.mark.parametrize('cid,final,value,text_ok,tree_ok', ONE_ELEMENT_REFUSALS,
                         ids=[c[0] for c in ONE_ELEMENT_REFUSALS])
def test_one_element_check_refusals(cid, final, value, text_ok, tree_ok):
    """Each departure from the one-element rule fails it; the text rule
    (difflib: one inserted line equal to the element) and the tree rule (the
    source tree plus one attribute-free, child-free root child with that
    text) are judged separately."""
    chk = TC.one_element_check(SRC.encode(), final(), value)
    assert chk['pass'] is False
    assert chk['text_rule']['pass'] is text_ok, chk['text_rule']
    assert chk['tree_rule']['pass'] is tree_ok, chk['tree_rule']


def test_one_element_check_refuses_a_source_that_holds_the_element():
    src = with_line(SRC, opt_line('false'))
    final = with_line(src, opt_line('true'))
    chk = TC.one_element_check(src.encode(), final.encode(), 'true')
    assert chk['pass'] is False and chk['tree_rule']['pass'] is False
    assert chk['text_rule']['pass'] is True     # only the tree sees the earlier element


@pytest.mark.parametrize('text,value', [
    (SRC, 'True'), (SRC, '1'), (SRC, 'on'),
    (with_line(SRC, opt_line('false')), 'true'),                     # already present
    (SRC.replace('</resonance_scattering>', f'<{OPT_TAG}>x</{OPT_TAG}></resonance_scattering>'),
     'true'),                                                          # present, nested
    (SRC.replace('settings>', 'config>'), 'true'),                     # another root
    (SRC.replace('  </resonance_scattering>\n</settings>', '  </resonance_scattering></settings>'),
     'true'),                                                          # closing tag not alone
])
def test_add_opt_in_line_refusals(text, value):
    with pytest.raises(ValueError):
        TC.add_opt_in_line(text, value)


# =================================================================== the classes and the N1 rule

def test_class_e_uses_abs_max_denominators():
    """E = max|new - old| / max|old| <= 1e-12. A signed old.max() would pass
    any change of an all-negative reference (denominator -1) and judge a
    mixed-sign one against its positive maximum (MD27)."""
    neg = np.array([-1.0, -2.0, -4.0])
    big = neg + np.array([0.0, 0.0, 1e-6])
    r = TC.class_e(big, neg)
    assert r['value'] == pytest.approx(1e-6 / 4.0, rel=1e-9) and r['pass'] is False
    assert r['denominator_max_abs_old'] == 4.0
    mixed = np.array([-4.0, 1.0])
    small = mixed + np.array([0.0, 3e-12])
    r = TC.class_e(small, mixed)
    assert r['value'] == pytest.approx(3e-12 / 4.0, rel=1e-3) and r['pass'] is True
    mid = mixed + np.array([0.0, 6e-12])            # 1.5e-12 of max|old|: fails
    assert TC.class_e(mid, mixed)['pass'] is False
    assert TC.class_e(np.zeros(3), np.zeros(3))['pass'] is True
    r = TC.class_e(np.array([0.0, 1e-300]), np.zeros(2))
    assert r['pass'] is False and r['value'] == math.inf
    with pytest.raises(ValueError):
        TC.class_e(np.zeros(2), np.zeros(3))


def test_class_m_is_monotone_against_max_abs_old():
    """M: new >= old - 1e-12 max|old| elementwise. An equal array passes (a
    tolerance of the wrong sign fails it); a decrease of a tiny element is
    judged against max|old|, not the element (MD28); any increase passes."""
    old = np.array([1.0e6, 1.0e-3, 2.0])
    assert TC.class_m(old.copy(), old)['pass'] is True
    assert TC.class_m(old.copy(), old)['value'] <= 0.0
    tiny = old - np.array([0.0, 1e-7, 0.0])         # 1e-13 of max|old|, 1e-4 of the element
    r = TC.class_m(tiny, old)
    assert r['pass'] is True and r['value'] == pytest.approx(1e-13, rel=1e-6)
    drop = old - np.array([0.0, 0.0, 3e-6])         # 3e-12 of max|old|
    r = TC.class_m(drop, old)
    assert r['pass'] is False and r['n_elements_decreased_beyond_tol'] == 1
    assert TC.class_m(old * 1.5, old)['pass'] is True
    neg = np.array([-5.0, -1.0])                    # tolerance 1e-12 x 5 (not x old.max() = -1)
    assert TC.class_m(neg - np.array([0.0, 4e-12]), neg)['pass'] is True
    assert TC.class_m(neg - np.array([0.0, 2e-11]), neg)['pass'] is False


def test_ifp_time_rule_and_scalar_e():
    old = 5.09e-5
    assert TC.class_m_scalar_ifp(old * (1 - 5e-13), old)['pass'] is True
    assert TC.class_m_scalar_ifp(old * (1 - 3e-12), old)['pass'] is False
    assert TC.class_m_scalar_ifp(old * (1 + 1e-3), old)['pass'] is True
    assert TC.class_m_scalar_ifp(old, old)['pass'] is True
    assert TC.scalar_e(1.0 + 5e-13, 1.0)['pass'] is True
    assert TC.scalar_e(1.0 - 3e-12, 1.0)['pass'] is False
    assert TC.scalar_e(-2.0 * (1 + 5e-13), -2.0)['pass'] is True


@pytest.mark.parametrize('r,ok', [(-1e-6, False), (-5e-13, True), (0.0, True), (1.3758e-8, True),
                                  (5e-5, True), (2e-4, False), (-3e-12, False)])
def test_lambda_rule_is_one_sided(r, ok):
    """N1: -1e-12 <= Lambda(new)/Lambda(ref) - 1 <= 1e-4: a decrease beyond
    roundoff fails (a symmetric |r| rule would pass r = -1e-6: MD25), and
    QD2 counts r >= -1e-12 as >= 0 (a strict r >= 0 would fail -5e-13: MD26)."""
    ref = 5.0905e-5
    res = TC.lambda_rule(ref * (1.0 + r), ref)
    assert res['pass'] is ok
    assert res['value'] == pytest.approx(r, abs=1e-15)


def test_json_leaf_diff_paths():
    a = {'x': 1, 'y': {'p': [1, 2], 'q': 'a'}, 'z': True}
    b = {'x': 1, 'y': {'p': [1, 3], 'q': 'a'}, 'z': 1, 'w': None}
    assert TC.json_leaf_diff(a, b) == [['w'], ['y', 'p'], ['z']]
    assert TC.json_leaf_diff(a, copy.deepcopy(a)) == []


# =================================================================== N2: the array classification

# The addendum table, written here (families by npz stem; '' = mesh A, 'r1_' = R1)
N2_KIND = {}
for _k, _stems in {
        'mom': ('nu_fission_mom', 'prompt_nu_fission_mom', 'delayed_nu_fission_mom',
                'r1_nu_fission_mom', 'r1_prompt_nu_fission_mom'),
        'born': ('nu_fission_tl', 'absorption', 'r1_delayed_nu_fission'),
        'plain': ('inverse_velocity', 'decay_rate', 'delayed_nu_fission_global',
                  'decay_constant_per_s', 'ifp_beta_num', 'ifp_beta_num_by_family', 'ifp_denom',
                  'k_combined', 'birth_fraction', 'r1_birth_fraction', 'bt_birth_fraction',
                  'r1_bt_birth_fraction'),
        'rowmom': ('r1_delayed_nu_fission_rowmom',),
        'ifp_time': ('ifp_time_num',),
        'bt': ('bt_nu_fission', 'bt_prompt_nu_fission', 'bt_delayed_nu_fission',
               'r1_bt_nu_fission', 'r1_bt_prompt_nu_fission', 'r1_bt_delayed_nu_fission'),
        'bt_mom': ('bt_absorption_mom',),
        'bt_derived': ('bt_transfer_nu_fission', 'bt_column_rel_error',
                       'r1_bt_transfer_nu_fission', 'r1_bt_column_rel_error'),
        'status': ('bt_column_status', 'r1_bt_column_status'),
        'desc': ('mesh_dims', 'mesh_lower_left', 'mesh_upper_right', 'r1_mesh_dims',
                 'r1_mesh_lower_left', 'r1_mesh_upper_right')}.items():
    for _s in _stems:
        N2_KIND[_s] = _k


def split_key(key):
    for sfx in ('_mean', '_std'):
        if key.endswith(sfx) and key[:-len(sfx)] in N2_KIND:
            return key[:-len(sfx)], sfx[1:]
    return (key, 'value') if key in N2_KIND else (None, None)


def e_val(new, old) -> float:
    a, b = np.asarray(new, dtype=float), np.asarray(old, dtype=float)
    den = float(np.abs(b).max()) if b.size else 0.0
    d = float(np.abs(a - b).max()) if a.size else 0.0
    return d / den if den > 0 else (0.0 if d == 0 else math.inf)


def e_ok(new, old) -> bool:
    return e_val(new, old) <= E_TOL


def e_slices_ok(new, old) -> bool:
    """E over the array and over every slice of axis 0 (born type)."""
    return e_ok(new, old) and all(e_ok(new[i], old[i]) for i in range(np.shape(old)[0]))


def m_ok(new, old) -> bool:
    a, b = np.asarray(new, dtype=float), np.asarray(old, dtype=float)
    return bool(np.all(a >= b - E_TOL * (np.abs(b).max() if b.size else 0.0)))


def m_slices_ok(new, old) -> bool:
    return m_ok(new, old) and all(m_ok(new[i], old[i]) for i in range(np.shape(old)[0]))


def bitwise(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def n2_mine(key, old, off, on) -> dict:
    """The addendum classification of one npz key, written here: (off vs old
    gated pass, on vs off gated pass). std: E where the mean is E, elsewhere
    R; the three global-tally std arrays are R in both arms (owner,
    2026-10-09); on vs off of a born-filtered std is R."""
    stem, stat = split_key(key)
    kind = N2_KIND[stem]
    std = stat == 'std'
    old, off, on = (np.asarray(x) for x in (old, off, on))
    if kind == 'desc':
        return {'off': bitwise(off, old), 'on': bitwise(on, off)}
    if kind == 'status':
        return {'off': bitwise(off, old), 'on': True}
    if kind == 'plain':
        if key in RECORDED_STD:
            return {'off': True, 'on': True}
        return {'off': e_ok(off, old), 'on': e_ok(on, off)}
    if kind == 'ifp_time':
        a = True if std else bool(float(off) >= float(old) * (1.0 - E_TOL))
        return {'off': a, 'on': e_ok(on, off)}
    if kind in ('mom', 'rowmom'):
        a = e_ok(off[0], old[0]) and (std or all(m_ok(off[m], old[m]) for m in (1, 2)))
        if kind == 'rowmom':
            b = all(e_ok(on[m], off[m]) for m in range(3))
        else:
            b = std or all(e_ok(on[m].sum(axis=1), off[m].sum(axis=1)) for m in range(3))
        return {'off': a, 'on': b}
    if kind == 'born':
        return {'off': e_ok(off, old),
                'on': std or e_ok(on.sum(axis=1), off.sum(axis=1))}
    if kind == 'bt':
        b = std or (e_slices_ok(on.sum(axis=2), off.sum(axis=2))
                    and e_ok(on.sum(axis=(0, 2)), off.sum(axis=(0, 2))))
        return {'off': e_slices_ok(off, old), 'on': b}
    if kind == 'bt_mom':
        a = e_slices_ok(off[:, 0], old[:, 0]) and (
            std or all(m_slices_ok(off[:, m], old[:, m]) for m in (1, 2)))
        b = std or all(e_slices_ok(on[:, m].sum(axis=2), off[:, m].sum(axis=2))
                       for m in range(3))
        return {'off': a, 'on': b}
    if kind == 'bt_derived':
        return {'off': e_slices_ok(off, old), 'on': True}
    raise AssertionError(kind)


def tool_arms(res) -> dict:
    return {side: all(c['pass'] for c in res[arm].values() if c['gated'])
            for side, arm in (('off', 'off_vs_old'), ('on', 'on_vs_off'))}


ND, NB, NF, NT = 4, 5, 6, 7
SHAPES = {'nu_fission_mom': (3, ND, NB), 'delayed_nu_fission_mom': (3, ND, NB, NF),
          'nu_fission_tl': (ND, NB), 'r1_delayed_nu_fission': (ND, NB, NF),
          'inverse_velocity': (ND,), 'decay_rate': (NF,), 'delayed_nu_fission_global': (NF,),
          'decay_constant_per_s': (NF,), 'ifp_beta_num': (), 'ifp_beta_num_by_family': (NF,),
          'ifp_denom': (), 'k_combined': (), 'birth_fraction': (ND,),
          'bt_birth_fraction': (NT, ND), 'r1_delayed_nu_fission_rowmom': (3, ND, NF),
          'ifp_time_num': (), 'bt_nu_fission': (NT, ND, NB),
          'bt_delayed_nu_fission': (NT, ND, NB, NF), 'bt_absorption_mom': (NT, 3, ND, NB),
          'bt_transfer_nu_fission': (NT, ND, NB), 'bt_column_rel_error': (NT, NB),
          'bt_column_status': (NT, NB), 'mesh_dims': (3,), 'mesh_lower_left': (3,)}


def base_array(stem, seed=0):
    rng = np.random.default_rng(int(sha_bytes(stem.encode())[:8], 16) + seed)
    shape = SHAPES[stem]
    if stem == 'bt_column_status':
        return rng.integers(1, 4, size=shape).astype(np.int8)
    if stem == 'mesh_dims':
        return np.array([16, 16, 1], dtype=np.int64)
    a = rng.uniform(0.5, 1.5, size=shape)
    if stem in ('bt_nu_fission', 'bt_delayed_nu_fission', 'bt_absorption_mom',
                'bt_transfer_nu_fission'):
        a = a * (10.0 ** -np.arange(NT)).reshape((NT,) + (1,) * (len(shape) - 1))
    return np.asarray(a)


def classify(key, old, off, on):
    stem, stat = TC.n2_split_key(key)
    assert (stem, stat) == split_key(key)
    return TC.classify_arrays(stem, stat, old, off, on)


@pytest.mark.parametrize('key', sorted(f'{s}_{st}' for s in SHAPES for st in ('mean', 'std')
                                       if N2_KIND[s] not in ('status', 'desc', 'bt_derived')
                                       and s not in ('decay_constant_per_s', 'birth_fraction',
                                                     'bt_birth_fraction'))
                         + ['decay_constant_per_s', 'birth_fraction', 'bt_birth_fraction',
                            'bt_transfer_nu_fission', 'bt_column_rel_error', 'bt_column_status',
                            'mesh_dims', 'mesh_lower_left'])
def test_n2_unchanged_and_born_reattributed_arrays_pass(key):
    """old = off; on re-attributes production between born (MeshBorn) bins
    at fixed (moment, born type, dest, family), keeping every born sum: every
    gated check passes in both arms; a born-filtered family records the
    per-bin re-attribution (class R)."""
    stem, _ = split_key(key)
    old = base_array(stem)
    off = old.copy()
    on = off.copy()
    axis = {'mom': 2, 'born': 1, 'bt': 2, 'bt_mom': 3}.get(N2_KIND[stem])
    if axis is not None and not key.endswith('_std'):
        on = np.moveaxis(on, axis, -1).copy()
        shift = 0.1 * on[..., 0]
        on[..., 0] -= shift
        on[..., 1] += shift
        on = np.moveaxis(on, -1, axis)
    res = classify(key, old, off, on)
    assert tool_arms(res) == {'off': True, 'on': True} == n2_mine(key, old, off, on)
    if axis is not None and not key.endswith('_std'):
        rec = [c for c in res['on_vs_off'].values() if not c['gated']]
        assert rec and max(c.get('n_bins_changed', 0) for c in rec) == 2


def _mutate(arr, idx, rel):
    a = np.array(arr, dtype=float, copy=True)
    a[idx] = a[idx] + rel * np.abs(np.asarray(arr, dtype=float)).max()
    return a


def _dest_shift(on, born_axis, dest_axis, frac=0.1):
    """Move production between two dest bins inside one born column: the
    sums over dest are kept, the sums over born are not."""
    a = np.moveaxis(np.array(on, dtype=float, copy=True), (dest_axis, born_axis), (-2, -1))
    s = frac * a[..., 0, 0]
    a[..., 0, 0] -= s
    a[..., 1, 0] += s
    return np.moveaxis(a, (-2, -1), (dest_axis, born_axis))


def _family_shift_m1(on, frac=0.1):
    """Moment 1 only: move production from family 0 to family 1 at dest 0
    (M0 and the sum over families kept; rowmom has no born filter, so on vs
    off is E on every moment)."""
    a = np.array(on, dtype=float, copy=True)
    s = frac * a[1, 0, 0]
    a[1, 0, 0] -= s
    a[1, 0, 1] += s
    return a


def _type_shift(on, frac=0.1):
    """Move production from born type 1 to 2 at every (dest, born): the sum
    over born type and MeshBorn is kept, the per-type MeshBorn sums are not."""
    a = np.array(on, dtype=float, copy=True)
    s = frac * a[1]
    a[1] -= s
    a[2] += s
    return a


# (case id, key, function (old) -> (off, on), expected {'off': ok, 'on': ok})
N2_CASES = [
    # MD11: moment 0 is E: an increase (which M passes) and a decrease fail
    ('mom_M0_increase', 'nu_fission_mom_mean', lambda o: (_mutate(o, (0, 1, 2), 1e-9),) * 2,
     {'off': False, 'on': True}),
    ('mom_M0_decrease', 'nu_fission_mom_mean', lambda o: (_mutate(o, (0, 1, 2), -1e-9),) * 2,
     {'off': False, 'on': True}),
    ('mom_M1_increase', 'nu_fission_mom_mean', lambda o: (_mutate(o, (1, 1, 2), 1e-3),) * 2,
     {'off': True, 'on': True}),
    ('mom_M2_decrease', 'nu_fission_mom_mean', lambda o: (_mutate(o, (2, 0, 0), -1e-9),) * 2,
     {'off': False, 'on': True}),
    ('mom_std_M1_any', 'nu_fission_mom_std', lambda o: (_mutate(o, (1, 1, 2), -0.5),) * 2,
     {'off': True, 'on': True}),
    ('mom_std_M0', 'nu_fission_mom_std', lambda o: (_mutate(o, (0, 1, 2), 1e-9),) * 2,
     {'off': False, 'on': True}),
    # MD44: the on-vs-off sum runs over the born axis, not the dest axis
    ('mom_on_dest_shift', 'nu_fission_mom_mean',
     lambda o: (o.copy(), _dest_shift(o, born_axis=2, dest_axis=1)), {'off': True, 'on': False}),
    ('mom_on_born_change', 'delayed_nu_fission_mom_mean',
     lambda o: (o.copy(), _mutate(o, (1, 0, 0, 3), 1e-6)), {'off': True, 'on': False}),
    ('born_on_dest_shift', 'nu_fission_tl_mean',
     lambda o: (o.copy(), _dest_shift(o, born_axis=1, dest_axis=0)), {'off': True, 'on': False}),
    ('born_on_dest_shift_family', 'r1_delayed_nu_fission_mean',
     lambda o: (o.copy(), _dest_shift(o, born_axis=1, dest_axis=0)), {'off': True, 'on': False}),
    ('born_off_change', 'nu_fission_tl_mean', lambda o: (_mutate(o, (2, 3), 1e-9),) * 2,
     {'off': False, 'on': True}),
    ('born_std_on_any', 'nu_fission_tl_std', lambda o: (o.copy(), _mutate(o, (2, 3), 0.3)),
     {'off': True, 'on': True}),
    # MD10: the DGB rows sum over MeshBorn per born type
    ('bt_on_type_shift', 'bt_nu_fission_mean', lambda o: (o.copy(), _type_shift(o)),
     {'off': True, 'on': False}),
    ('bt_on_type_shift_family', 'bt_delayed_nu_fission_mean', lambda o: (o.copy(), _type_shift(o)),
     {'off': True, 'on': False}),
    ('bt_on_dest_shift', 'bt_nu_fission_mean',
     lambda o: (o.copy(), _dest_shift(o, born_axis=2, dest_axis=1)), {'off': True, 'on': False}),
    ('bt_mom_on_type_shift', 'bt_absorption_mom_mean', lambda o: (o.copy(), _type_shift(o)),
     {'off': True, 'on': False}),
    # a DGB difference in a small born-type slice is judged against that slice
    ('bt_off_small_slice', 'bt_nu_fission_mean',
     lambda o: (_mutate(o, (6, 1, 1), 1e-15),) * 2, {'off': False, 'on': True}),
    ('bt_std_off_small_slice', 'bt_nu_fission_std',
     lambda o: (_mutate(o, (6, 1, 1), 1e-15),) * 2, {'off': False, 'on': True}),
    ('bt_mom_M0_small_slice', 'bt_absorption_mom_mean',
     lambda o: (_mutate(o, (5, 0, 1, 1), 1e-14),) * 2, {'off': False, 'on': True}),
    ('bt_mom_M1_decrease_small_slice', 'bt_absorption_mom_mean',
     lambda o: (_mutate(o, (5, 1, 1, 1), -1e-14),) * 2, {'off': False, 'on': True}),
    ('bt_mom_M1_increase', 'bt_absorption_mom_mean',
     lambda o: (_mutate(o, (0, 1, 1, 1), 1e-2),) * 2, {'off': True, 'on': True}),
    ('bt_derived_off', 'bt_transfer_nu_fission', lambda o: (_mutate(o, (6, 1, 1), 1e-15),) * 2,
     {'off': False, 'on': True}),
    ('bt_derived_on_any', 'bt_column_rel_error', lambda o: (o.copy(), o * 3.0),
     {'off': True, 'on': True}),
    ('status_off', 'bt_column_status',
     lambda o: (np.where(np.arange(o.size).reshape(o.shape) == 3, 3, o).astype(o.dtype), ) * 2,
     {'off': False, 'on': True}),
    ('status_on', 'bt_column_status', lambda o: (o.copy(), np.full_like(o, 3)),
     {'off': True, 'on': True}),
    ('desc_dtype', 'mesh_dims', lambda o: (o.astype(np.int32), o.astype(np.int32)),
     {'off': False, 'on': True}),
    ('desc_on_1ulp', 'mesh_lower_left', lambda o: (o.copy(), np.nextafter(o, 2 * o)),
     {'off': True, 'on': False}),
    ('rowmom_M0', 'r1_delayed_nu_fission_rowmom_mean', lambda o: (_mutate(o, (0, 1, 1), 1e-9),) * 2,
     {'off': False, 'on': True}),
    ('rowmom_M1_increase_off_and_on', 'r1_delayed_nu_fission_rowmom_mean',
     lambda o: (_mutate(o, (1, 1, 1), 1e-3), _mutate(o, (1, 1, 1), 2e-3)),
     {'off': True, 'on': False}),
    ('rowmom_on_M1_family_shift', 'r1_delayed_nu_fission_rowmom_mean',
     lambda o: (o.copy(), _family_shift_m1(o)), {'off': True, 'on': False}),
    ('rowmom_std_M0', 'r1_delayed_nu_fission_rowmom_std',
     lambda o: (_mutate(o, (0, 1, 1), 1e-9),) * 2, {'off': False, 'on': True}),
    ('ifp_time_increase', 'ifp_time_num_mean', lambda o: (o * (1 + 1e-6), o * (1 + 1e-6)),
     {'off': True, 'on': True}),
    ('ifp_time_decrease', 'ifp_time_num_mean', lambda o: (o * (1 - 3e-12),) * 2,
     {'off': False, 'on': True}),
    ('ifp_time_on_changes', 'ifp_time_num_mean', lambda o: (o.copy(), o * (1 + 1e-9)),
     {'off': True, 'on': False}),
    ('ifp_time_std_off_any', 'ifp_time_num_std', lambda o: (o * 1.5, o * 1.5),
     {'off': True, 'on': True}),
    ('ifp_time_std_on', 'ifp_time_num_std', lambda o: (o.copy(), o * (1 + 1e-9)),
     {'off': True, 'on': False}),
    ('k_combined_mean_stays_E', 'k_combined_mean', lambda o: (o * (1 + 1e-10), o * (1 + 2e-10)),
     {'off': False, 'on': False}),
]
# MD46: every other std (IFP, inverse velocity, mesh tallies) stays gated
for _key in ('inverse_velocity_std', 'ifp_denom_std', 'ifp_beta_num_std',
             'ifp_beta_num_by_family_std', 'nu_fission_tl_std', 'nu_fission_mom_std',
             'r1_delayed_nu_fission_std', 'bt_nu_fission_std', 'bt_birth_fraction',
             'decay_rate_mean', 'delayed_nu_fission_global_mean', 'decay_constant_per_s'):
    N2_CASES.append((f'still_gated_{_key}', _key,
                     lambda o: (np.asarray(o) * (1 + 1e-10), np.asarray(o) * (1 + 1e-10)),
                     {'off': False, 'on': True}))


@pytest.mark.parametrize('cid,key,make,want', N2_CASES, ids=[c[0] for c in N2_CASES])
def test_n2_classification_rules(cid, key, make, want):
    """The tool's gated verdict per arm equals the addendum table (n2_mine)
    and the expected outcome of each targeted fixture."""
    stem, _ = split_key(key)
    old = base_array(stem)
    off, on = make(old)
    res = classify(key, old, off, on)
    assert n2_mine(key, old, off, on) == want
    assert tool_arms(res) == want, res


@pytest.mark.parametrize('key', sorted(RECORDED_STD))
def test_n2_reclassified_std_recorded_in_both_arms_with_value_and_class(key):
    """The three global-tally std arrays (owner, 2026-10-09) are class R in
    BOTH arms (MD47), gated in neither, and each record keeps its class-E
    value, the original class E and limit 1e-12 and its outcome (MD48)."""
    stem, _ = split_key(key)
    old = base_array(stem) if stem in SHAPES else np.float64(0.0004)
    off = np.asarray(old) * (1 + 5e-11)
    on = off * (1 - 4e-11)
    res = classify(key, old, off, on)
    assert tool_arms(res) == {'off': True, 'on': True}
    for arm, (new, ref) in (('off_vs_old', (off, old)), ('on_vs_off', (on, off))):
        checks = res[arm]
        assert all(not c['gated'] for c in checks.values()), checks
        (rec,) = checks.values()
        assert rec['class'] == 'R' and rec['original_class'] == 'E'
        assert rec['original_limit'] == 1e-12 and rec['original_class_pass'] is False
        assert rec['value'] == pytest.approx(e_val(new, ref), rel=1e-12)
    # within 1e-12 the original class would have passed, and that is recorded too
    res = classify(key, old, np.asarray(old) * (1 + 1e-13), np.asarray(old) * (1 + 1e-13))
    assert all(c['original_class_pass'] for arm in ('off_vs_old', 'on_vs_off')
               for c in res[arm].values())


def test_n2_reclassification_names_exactly_the_three_keys():
    """N2_RECORDED_STD is the three keys of the owner decision, no pattern:
    every other key of the table whose name ends in _std stays gated."""
    assert set(TC.N2_RECORDED_STD) == RECORDED_STD
    assert TC.N2_RECLASSIFICATION['keys'] == list(TC.N2_RECORDED_STD)
    assert TC.N2_RECLASSIFICATION['original_class'] == 'E'
    assert TC.N2_RECLASSIFICATION['arms'] == ['off_vs_old', 'on_vs_off']
    # the first record's values, as the execution record states them
    assert TC.N2_RECLASSIFICATION['first_record_values'] == {
        'decay_rate_std': [3.37e-12, 2.44e-12],
        'delayed_nu_fission_global_std': [2.44e-12, 2.33e-12],
        'k_combined_std': [3.87e-11, 5.06e-11]}
    # (ifp_time_num_std: R in the off arm, its mean being M; E on vs off)
    gated_std = [f'{s}_std' for s, k in N2_KIND.items()
                 if k not in ('status', 'desc', 'bt_derived', 'ifp_time')
                 and s not in ('decay_constant_per_s', 'birth_fraction', 'r1_birth_fraction',
                               'bt_birth_fraction', 'r1_bt_birth_fraction')]
    for key in gated_std:
        if key in RECORDED_STD:
            continue
        stem, _ = split_key(key)
        shape = SHAPES.get(stem) or SHAPES.get(stem.removeprefix('r1_')) or ()
        if stem in ('prompt_nu_fission_mom', 'r1_nu_fission_mom', 'r1_prompt_nu_fission_mom'):
            shape = SHAPES['nu_fission_mom']
        elif stem in ('absorption',):
            shape = SHAPES['nu_fission_tl']
        elif stem in ('bt_prompt_nu_fission', 'r1_bt_nu_fission', 'r1_bt_prompt_nu_fission'):
            shape = SHAPES['bt_nu_fission']
        elif stem == 'r1_bt_delayed_nu_fission':
            shape = SHAPES['bt_delayed_nu_fission']
        old = np.random.default_rng(len(key)).uniform(0.5, 1.5, size=shape)
        res = classify(key, old, old * (1 + 1e-10), old * (1 + 1e-10))
        assert tool_arms(res)['off'] is False, key
        assert any(c['gated'] for c in res['off_vs_old'].values()), key


def test_n2_split_key_and_unknown_keys():
    assert TC.n2_split_key('r1_bt_nu_fission_std') == ('r1_bt_nu_fission', 'std')
    assert TC.n2_split_key('bt_column_status') == ('bt_column_status', 'value')
    assert TC.n2_split_key('k_combined_std') == ('k_combined', 'std')
    assert TC.n2_split_key('foo_mean') == (None, None)
    assert TC.n2_split_key('r2_nu_fission_mean') == (None, None)
    assert set(TC.N2_FAMILIES) == set(N2_KIND)


# =============================================================== registry: the version-2 CE kernel

BL_LIB = sha_bytes(b'synthetic libopenmc of the build of record')
BL_COMMIT = '4d' * 20
BL_EXE = sha_bytes(b'synthetic openmc executable of the build of record')
BL_BUILD = (BL_LIB, BL_COMMIT)
ABSENT_RECORD = '00runs/nowhere/p7b2-build/build_record.json'


def make_v2(tmp, *, name, key='A', seed=801, build=BL_BUILD, exe=BL_EXE, flag=True, attr=1,
            br=None, spec_edit=None, man_edit=None, **kw):
    """A synthetic version-2 CE kernel: the P7b3 synthetic CE kernel with
    the P7b4 D1 additions written as the exporter writes them (manifest
    build_record, secondary_birth_inheritance, statepoint_opt_in_attribute;
    a version-2 spec with the flag and the expected build; the run's binary
    the spec's expected build)."""
    k = P7B3.make_ce(tmp, key=key, name=name, seed=seed, build=build, **kw)
    br = dict(br or {'path': ABSENT_RECORD, 'sha256': BUILD_RECORD_SHA})

    def ri(r):
        r['openmc_binary']['sha256'] = exe
    k.edit_run(ri)

    def sp(s):
        s.update(artifact_schema_version=2, secondary_birth_inheritance=flag,
                 expected_build={'build_record': dict(br), 'executable_sha256': exe,
                                 'libopenmc_sha256': build[0], 'commit_hash_printed': build[1]})
        if spec_edit is not None:
            spec_edit(s)
    k.edit_run(sp, what='spec')

    def mm(m):
        m.update(artifact_schema_version=2, build_record=dict(br),
                 secondary_birth_inheritance=flag,
                 statepoint_opt_in_attribute={'value': attr, 'dtype': 'int8', 'on': attr > 0})
        m['openmc_run_binary']['sha256'] = exe
        if man_edit is not None:
            man_edit(m)
    k.edit(mm)
    return k


def open_ce(k, strict=False):
    return tfm.open_artifact(k.root, pin=P1.sha256(k.npz), strict=strict)


def test_v2_registry_entry_is_the_v1_layout_with_version_2():
    v1, v2 = readers.TFM_C_CE_FIXED_SOURCE, readers.TFM_C_CE_FIXED_SOURCE_V2
    assert v2.key == V2_KEY and v1.key == V1_KEY
    assert tfm.lookup_producer({'phase': V2_KEY[0], 'kind': V2_KEY[1],
                                'artifact_schema_version': 2}) is v2
    assert tfm.lookup_producer({'phase': V1_KEY[0], 'kind': V1_KEY[1],
                                'artifact_schema_version': 1}) is v1
    for f in ('manifest_name', 'npz_name', 'h5_name', 'std_suffix', 'role', 'time_moments',
              'born_type', 'run_tool', 'spec_name'):
        assert getattr(v2, f) == getattr(v1, f), f
    assert readers.CE_PRODUCERS == (v1, v2)
    assert v2 not in readers.MG_PRODUCERS
    with pytest.raises(TFMDataError, match='unknown producer'):
        tfm.lookup_producer({'phase': 'TFM-C P7', 'kind': 'ce fixed-source kernel',
                             'artifact_schema_version': 3})
    with pytest.raises(TFMDataError, match='unknown producer'):
        tfm.lookup_producer({'phase': 'TFM-C P7b4', 'kind': 'ce fixed-source kernel',
                             'artifact_schema_version': 2})
    # the tool writes what the registry reads
    assert (TC.CE_PHASE, TC.KIND_CE_FS, TC.CE_SPEC_VERSION) == V2_KEY
    assert TC.CE_FS_NPZ == v2.npz_name and TC.CE_SPEC == v2.spec_name
    assert TC.CE_RUN_TOOL == v2.run_tool


@pytest.mark.parametrize('key', ['A', 'R1'])
def test_v2_kernel_opens_clean(tmp_path, key):
    k = make_v2(tmp_path, name=f'v2{key}', key=key)
    ds = open_ce(k)
    assert ds.key == V2_KEY and ds.producer is readers.TFM_C_CE_FIXED_SOURCE_V2
    assert ds.checks.refusals == [] and ds.checks.warnings == []
    v = ds.checks.checks['provenance_chain']['values']
    assert v['chain_verified'] is True and v['build_record_present'] is False
    assert v['secondary_birth_inheritance'] is True
    assert np.array_equal(ds.load('nu_fission_time', key), k.arrays['A_mean'])
    assert ds.build == BL_BUILD


def _br_file(tmp, text=b'{"x": 1}\n'):
    p = Path(tmp) / 'record_on_disk' / 'build_record.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text)
    return p


V2_REFUSALS = [
    # MD18: the build record is required
    ('no_build_record', {'man_edit': lambda m: m.pop('build_record')}),
    ('build_record_no_sha', {'man_edit': lambda m: m['build_record'].pop('sha256')}),
    ('build_record_bad_sha', {'man_edit': lambda m: m['build_record'].update(sha256='8356a9ce')}),
    ('build_record_empty_path', {'man_edit': lambda m: m['build_record'].update(path='')}),
    # MD45: the opt-in is a bool equal to the recorded statepoint attribute
    ('flag_int', {'man_edit': lambda m: m.update(secondary_birth_inheritance=1)}),
    ('flag_string', {'man_edit': lambda m: m.update(secondary_birth_inheritance='true')}),
    ('flag_missing', {'man_edit': lambda m: m.pop('secondary_birth_inheritance')}),
    ('attribute_not_the_flag', {'attr': 0}),
    ('attribute_value_bool', {'man_edit': lambda m: m['statepoint_opt_in_attribute'].update(
        value=True)}),
    ('attribute_missing', {'man_edit': lambda m: m.pop('statepoint_opt_in_attribute')}),
    ('attribute_off_flag_on_record_off', {'flag': False, 'attr': 1}),
    # the spec: version 2, the same flag and build record; the run's binary
    ('spec_version_1', {'spec_edit': lambda s: s.update(artifact_schema_version=1)}),
    ('spec_flag_differs', {'spec_edit': lambda s: s.update(secondary_birth_inheritance=False)}),
    ('spec_flag_int', {'spec_edit': lambda s: s.update(secondary_birth_inheritance=1)}),
    ('spec_build_record_differs', {'spec_edit': lambda s: s['expected_build']['build_record']
                                   .update(sha256='f' * 64)}),
    ('run_exe_not_expected', {'spec_edit': lambda s: s['expected_build'].update(
        executable_sha256='e' * 64)}),
    ('run_commit_not_expected', {'spec_edit': lambda s: s['expected_build'].update(
        commit_hash_printed='5' * 40)}),
    ('run_lib_not_expected', {'spec_edit': lambda s: s['expected_build'].update(
        libopenmc_sha256='6' * 64)}),
]


@pytest.mark.parametrize('cid,kw', V2_REFUSALS, ids=[c[0] for c in V2_REFUSALS])
def test_v2_kernel_refusals_are_provenance_chain(tmp_path, cid, kw):
    """A version-2 kernel missing a D1 field, with a non-bool opt-in, an
    attribute that is not the flag, a spec that is not its own version-2
    spec, or a run binary that is not the expected build is refused by the
    provenance chain (exit 2 in the check CLI); nothing else is refused."""
    ds = open_ce(make_v2(tmp_path, name=cid, **kw))
    assert ds.checks.refusals == ['provenance_chain'], ds.checks.to_dict()['checks']
    with pytest.raises(TFMDataError):
        open_ce(make_v2(tmp_path, name=cid + '_strict', **kw), strict=True)


def test_v2_build_record_on_disk_is_hashed(tmp_path):
    """A build record on disk must have the recorded sha256."""
    p = _br_file(tmp_path)
    good = make_v2(tmp_path, name='on_disk', br={'path': str(p), 'sha256': sha_file(p)})
    ds = open_ce(good)
    assert ds.checks.refusals == []
    assert ds.checks.checks['provenance_chain']['values']['build_record_present'] is True
    bad = make_v2(tmp_path, name='on_disk_other', br={'path': str(p), 'sha256': BUILD_RECORD_SHA})
    assert open_ce(bad).checks.refusals == ['provenance_chain']


V2_FIRST_LEVEL = [
    ('no_build_record', {'man_edit': lambda m: m.pop('build_record')}),
    ('build_record_bad_sha', {'man_edit': lambda m: m['build_record'].update(sha256='8356a9ce')}),
    ('flag_int', {'man_edit': lambda m: m.update(secondary_birth_inheritance=1)}),
    ('attribute_not_the_flag', {'attr': 0})]


@pytest.mark.parametrize('cid,kw', V2_FIRST_LEVEL, ids=[c[0] for c in V2_FIRST_LEVEL])
def test_v2_first_level_checks_refuse_without_the_run_spec(tmp_path, cid, kw):
    """Without its run spec on disk (the chain then only warns and the spec
    checks do not run), a version-2 manifest without build_record, with a
    malformed one, a non-bool opt-in or an attribute that is not the flag
    is still refused, by the manifest's own version-2 checks (MD18a)."""
    ctrl = make_v2(tmp_path, name='nospec_ctrl')
    (ctrl.run / P7B3.CE_SPEC).unlink()
    ds = open_ce(ctrl)
    assert ds.checks.refusals == [] and ds.checks.warnings == ['provenance_chain']
    k = make_v2(tmp_path, name=f'nospec_{cid}', **kw)
    (k.run / P7B3.CE_SPEC).unlink()
    ds = open_ce(k)
    assert ds.checks.refusals == ['provenance_chain'], ds.checks.to_dict()['checks']


def _break_containment(k, d=1, b=1):
    """M1 of one element below its lower bound sum_j A_j t_lo,j (an (n,xn)
    secondary has tau < t), as in p7-r1's R1 kernels."""
    def fn(arr):
        e = arr['edges_A_s']
        lo = (arr['A_mean'][d, b] * e[:-1]).sum()
        assert lo > 0
        m = arr['M_mean'].copy()
        m[1, d, b] = 0.9 * lo
        arr['M_mean'] = m
    P7B3._rewrite_ce(k, fn)


@pytest.mark.parametrize('version', [1, 2])
def test_kernels_are_refused_by_containment_alone(tmp_path, version):
    """MD19: a version-1 kernel shaped like p7-r1's R1 kernels (M1 below
    its lower bound in one element) still reads and is refused by
    containment alone, not at read; so is a version-2 kernel."""
    k = (P7B3.make_ce(tmp_path, key='R1', name='v1r1') if version == 1 else
         make_v2(tmp_path, key='R1', name='v2r1'))
    assert open_ce(k).checks.refusals == []
    _break_containment(k)
    ds = open_ce(k)
    assert ds.key == (V1_KEY if version == 1 else V2_KEY)
    assert ds.checks.refusals == ['kernel_containment']
    assert ds.checks.status('provenance_chain') == 'pass'
    assert ds.checks.status('producer_registered') == 'pass'


# =================================================================== D5: the build-link record

def bl_v_output(commit):
    return ('                %%%%%%%%%%%%%%%\n | The OpenMC Monte Carlo Code\n'
            'OpenMC version 0.16.1-dev67\n' + (f'Commit hash: {commit}\n' if commit else '')
            + 'Copyright (c) 2011-2026 MIT, UChicago Argonne LLC, and contributors\n'
              'MPI enabled:           no\n')


def write_build_link(tmp, kernels, *, name='bl', nm_edit=None, cm_edit=None, rec_edit=None,
                     br=None):
    """Synthetic D5 records: the D3 neutrality manifest, the D4 convention
    record and the build-link record pinning ``kernels`` (manifest sha256 ->
    directory), as tools/tfm_c.py build-link writes them; the edit hooks
    change one field each (the record's after its citations were hashed).
    Returns (record path, sha256)."""
    root = Path(tmp) / name
    nm = {'kind': 'tfm_c neutrality', 'phase': 'TFM-C P7b4', 'pass': True,
          'reference_clean_base': {'statepoint': '00runs/tfm_b_p1/2026-10-01/clean_base/'
                                                 'statepoint.150.h5',
                                   'statepoint_sha256': CLEAN_BASE_SHA},
          'binary': {'path': '/opt/fake/openmc-p7b/bin/openmc',
                     'openmc_v_output': bl_v_output(BL_COMMIT), 'executable_sha256': BL_EXE,
                     'libopenmc_sha256': BL_LIB, 'commit_hash_printed': BL_COMMIT,
                     'build_record_sha256': (br or {}).get('sha256', BUILD_RECORD_SHA)}}
    cm = {'kind': 'tfm_c convention measurement', 'phase': 'TFM-C P7b4', 'verdict': 'P3/P5 stand'}
    if nm_edit is not None:
        nm_edit(nm)
    if cm_edit is not None:
        cm_edit(cm)
    nsha = write_json(root / 'neutrality' / 'manifest.json', nm)
    csha = write_json(root / 'convention' / 'manifest.json', cm)
    rec = {'artifact_schema_version': 1, 'kind': 'tfm_c build link', 'phase': 'TFM-C P7b',
           'build_record': dict(br or {'path': ABSENT_RECORD, 'sha256': BUILD_RECORD_SHA}),
           'build': {'libopenmc_sha256': BL_LIB, 'commit_printed': BL_COMMIT,
                     'executable_sha256': BL_EXE},
           'neutrality': {'path': str(root / 'neutrality' / 'manifest.json'), 'sha256': nsha,
                          'pass': True},
           'reference_clean_base': {'statepoint_sha256': CLEAN_BASE_SHA,
                                    'statepoint': nm['reference_clean_base']['statepoint']},
           'convention': {'path': str(root / 'convention' / 'manifest.json'), 'sha256': csha,
                          'verdict': 'P3/P5 stand'},
           'secondary_birth_inheritance': True,
           'kernels': {k.manifest_sha: str(k.root) for k in kernels}}
    if rec_edit is not None:
        rec_edit(rec, root)
    path = root / 'link' / 'manifest.json'
    return path, write_json(path, rec)


@pytest.fixture(scope='module')
def v2k(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('v2k')
    return {'tmp': tmp, 'A': make_v2(tmp, name='kA', key='A', seed=801),
            'R1': make_v2(tmp, name='kR1', key='R1', seed=802)}


def test_build_link_loads_through_load_gate_record(v2k, tmp_path):
    """A complete build link: load_gate_record dispatches it to
    load_build_link, which returns a GateRecord covering the build of record
    (libopenmc sha256, printed commit), pinning the kernel manifests, with
    the clean-base reference d8c9a539... of the cited neutrality manifest; a
    build record not on disk is a warning."""
    ks = [v2k['A'], v2k['R1']]
    path, sha = write_build_link(tmp_path, ks)
    for g in (tfm.load_gate_record(path, sha), tfm.load_gate_record(path.parent, sha),
              validate.load_build_link(path, sha)):
        assert isinstance(g, validate.GateRecord)
        assert (g.kind, g.phase, g.sha256) == ('tfm_c build link', 'TFM-C P7b', sha)
        assert g.builds == [BL_BUILD] and g.covers_build(BL_BUILD)
        assert not g.covers_build(P1.BUILD_1) and not g.covers_build((BL_LIB, P1.BUILD_1[1]))
        assert g.neutrality_reference == CLEAN_BASE_SHA
        assert set(g.pinned_artifacts) == {k.manifest_sha for k in ks}
        assert all(g.pins(open_ce(k)) for k in ks)
        assert g.record.refusals == [] and g.record.warnings == ['build_link_build_record']
        assert 'gate_record_kind' not in g.record.checks
        assert g.record.checks['gate_record_neutrality_reference']['status'] == 'pass'


def _edit_kernel(tmp, name, **kw):
    return lambda: [make_v2(tmp, name=name, **kw)]


# (case id, build_link kwargs (tmp, kernels) -> dict, expected refusals)
BL_REFUSALS = [
    ('wrong_phase', lambda t, ks: {'rec_edit': lambda r, root: r.update(phase='TFM-C P7')},
     {'build_link_kind'}),
    ('build_incomplete', lambda t, ks: {'rec_edit': lambda r, root: r['build'].pop(
        'executable_sha256')}, {'build_link_build', 'build_link_neutrality'}),
    # MD35: the build record of record, by its sha256 (alone wrong everywhere)
    ('build_record_other_sha_everywhere', lambda t, ks: {
        'br': {'path': ABSENT_RECORD, 'sha256': 'f' * 64},
        'kernels': [make_v2(t, name='kf', br={'path': ABSENT_RECORD, 'sha256': 'f' * 64})]},
     {'build_link_build_record'}),
    ('build_record_on_disk_other_sha', lambda t, ks: {
        'rec_edit': lambda r, root: r['build_record'].update(path=str(_br_file(root)))},
     {'build_link_build_record'}),
    # failed neutrality
    ('neutrality_record_not_passed', lambda t, ks: {
        'rec_edit': lambda r, root: r['neutrality'].update(**{'pass': False})},
     {'build_link_neutrality'}),
    ('neutrality_failed', lambda t, ks: {'nm_edit': lambda m: m.update(**{'pass': False})},
     {'build_link_neutrality', 'gate_record_neutrality_reference'}),
    ('neutrality_kind', lambda t, ks: {'nm_edit': lambda m: m.update(kind='tfm_c neutrality n0')},
     {'build_link_neutrality'}),
    # MD14: the printed commit of the D3 manifest
    ('neutrality_other_commit', lambda t, ks: {'nm_edit': lambda m: m['binary'].update(
        openmc_v_output=bl_v_output('5e' * 20))},
     {'build_link_neutrality', 'gate_record_neutrality_reference'}),
    ('neutrality_abbreviated_commit', lambda t, ks: {'nm_edit': lambda m: m['binary'].update(
        openmc_v_output=bl_v_output(BL_COMMIT[:12]))}, {'build_link_neutrality'}),
    ('neutrality_no_commit', lambda t, ks: {'nm_edit': lambda m: m['binary'].update(
        openmc_v_output=bl_v_output(None))}, {'build_link_neutrality'}),
    # MD36 and the other binary values of the D3 manifest
    ('neutrality_other_lib', lambda t, ks: {'nm_edit': lambda m: m['binary'].update(
        libopenmc_sha256='7' * 64)}, {'build_link_neutrality'}),
    ('neutrality_other_exe', lambda t, ks: {'nm_edit': lambda m: m['binary'].update(
        executable_sha256='7' * 64)}, {'build_link_neutrality'}),
    ('neutrality_other_build_record', lambda t, ks: {'nm_edit': lambda m: m['binary'].update(
        build_record_sha256='7' * 64)}, {'build_link_neutrality'}),
    ('neutrality_changed_after_pinning', lambda t, ks: {
        'rec_edit': lambda r, root: Path(r['neutrality']['path']).write_text('{"pass": true}')},
     {'build_link_neutrality', 'gate_record_neutrality_reference'}),
    ('neutrality_missing', lambda t, ks: {
        'rec_edit': lambda r, root: r['neutrality'].update(path=str(root / 'nowhere.json'))},
     {'build_link_neutrality'}),
    # MD13: the clean-base reference, in the D3 manifest and in the record
    ('wrong_reference_in_manifest', lambda t, ks: {'nm_edit': lambda m: m[
        'reference_clean_base'].update(statepoint_sha256=P1.OTHER_BASE)},
     {'build_link_neutrality'}),
    ('wrong_reference_in_record', lambda t, ks: {'rec_edit': lambda r, root: r[
        'reference_clean_base'].update(statepoint_sha256=P1.OTHER_BASE)},
     {'build_link_neutrality'}),
    ('no_reference_in_record', lambda t, ks: {'rec_edit': lambda r, root: r.pop(
        'reference_clean_base')}, {'build_link_neutrality'}),
    # MD12: the verdict
    ('verdict_rerun_in_record', lambda t, ks: {'rec_edit': lambda r, root: r[
        'convention'].update(verdict='rerun')}, {'build_link_convention'}),
    ('verdict_rerun_in_file', lambda t, ks: {'cm_edit': lambda c: c.update(verdict='rerun')},
     {'build_link_convention'}),
    ('convention_kind', lambda t, ks: {'cm_edit': lambda c: c.update(kind='tfm_c convention')},
     {'build_link_convention'}),
    ('convention_changed_after_pinning', lambda t, ks: {
        'rec_edit': lambda r, root: Path(r['convention']['path']).write_text(
            '{"kind": "tfm_c convention measurement", "verdict": "P3/P5 stand", "x": 1}')},
     {'build_link_convention'}),
    ('convention_missing', lambda t, ks: {'rec_edit': lambda r, root: r['convention'].update(
        path=str(root / 'nowhere.json'))}, {'build_link_convention'}),
    # the opt-in
    ('opt_in_int', lambda t, ks: {'rec_edit': lambda r, root: r.update(
        secondary_birth_inheritance=1)}, {'build_link_opt_in', 'build_link_kernels'}),
    # MD15: the kernels' opt-in
    ('kernels_opt_in_differs', lambda t, ks: {'rec_edit': lambda r, root: r.update(
        secondary_birth_inheritance=False)}, {'build_link_kernels'}),
    # MD37: pinned kernels on disk with their sha256
    ('kernel_missing', lambda t, ks: {'rec_edit': lambda r, root: r.update(
        kernels={ks[0].manifest_sha: str(root / 'nowhere')})}, {'build_link_kernels'}),
    ('kernel_other_sha', lambda t, ks: {'rec_edit': lambda r, root: r.update(
        kernels={'0' * 64: str(ks[0].root)})}, {'build_link_kernels'}),
    ('no_kernel', lambda t, ks: {'rec_edit': lambda r, root: r.update(kernels={})},
     {'build_link_kernels'}),
]


@pytest.mark.parametrize('cid,kw,expect', BL_REFUSALS, ids=[c[0] for c in BL_REFUSALS])
def test_build_link_refusals(v2k, tmp_path, cid, kw, expect):
    """Each negative fixture is refused (TFMDataError, exit 2 in run_tfm and
    the check CLI) by exactly the expected checks."""
    ks = [v2k['A']]
    opts = kw(tmp_path, ks)
    path, sha = write_build_link(tmp_path, opts.pop('kernels', ks), **opts)
    with pytest.raises(TFMDataError) as exc:
        tfm.load_gate_record(path, sha)
    got = set(exc.value.record.refusals)
    assert got == expect, exc.value.record.to_dict()['checks']


@pytest.mark.parametrize('pin', ['', '0' * 64])
def test_build_link_pin(v2k, tmp_path, pin):
    path, _ = write_build_link(tmp_path, [v2k['A']])
    with pytest.raises(TFMDataError) as exc:
        tfm.load_gate_record(path, pin)
    assert set(exc.value.record.refusals) == {'build_link_pinned'}
    with pytest.raises(TFMDataError) as exc:
        validate.load_build_link(tmp_path / 'nowhere' / 'manifest.json', '0' * 64)
    assert set(exc.value.record.refusals) == {'build_link_present'}


KERNEL_REFUSALS = [
    ('kernel_v1', lambda t: P7B3.make_ce(t, key='A', name='kv1', build=BL_BUILD)),
    ('kernel_without_build_record', lambda t: make_v2(t, name='knobr',
                                                      man_edit=lambda m: m.pop('build_record'))),
    ('kernel_other_build_record', lambda t: make_v2(t, name='kobr', br={
        'path': ABSENT_RECORD, 'sha256': 'f' * 64})),
    ('kernel_opt_in_off', lambda t: make_v2(t, name='koff', flag=False, attr=0)),
    ('kernel_opt_in_int', lambda t: make_v2(t, name='kint', man_edit=lambda m: m.update(
        secondary_birth_inheritance=1))),
    ('kernel_v2_fields_version_1', lambda t: make_v2(t, name='kv2v1', man_edit=lambda m: m.update(
        artifact_schema_version=1))),
    ('kernel_other_lib', lambda t: make_v2(t, name='klib', build=('8' * 64, BL_COMMIT))),
    ('kernel_other_commit', lambda t: make_v2(t, name='kcom', build=(BL_LIB, '9' * 40))),
]


@pytest.mark.parametrize('cid,make', KERNEL_REFUSALS, ids=[c[0] for c in KERNEL_REFUSALS])
def test_build_link_kernel_refusals(v2k, tmp_path, cid, make):
    """A pinned kernel that is not a version-2 kernel of the record's build,
    build record and opt-in refuses the record (build_link_kernels), also
    beside a good kernel."""
    bad = make(tmp_path)
    path, sha = write_build_link(tmp_path, [v2k['A'], bad])
    with pytest.raises(TFMDataError) as exc:
        tfm.load_gate_record(path, sha)
    assert set(exc.value.record.refusals) == {'build_link_kernels'}
    per = exc.value.record.checks['build_link_kernels']['values']['kernels']
    assert set(per) == {v2k['A'].manifest_sha, bad.manifest_sha}


def test_build_link_with_the_build_record_on_disk(v2k, tmp_path, monkeypatch):
    """With the build record on disk (its sha256 the build of record's,
    here a synthetic record and constant), the loader reads it: it must name
    the record's build (sha256.prefix_lib, branch_head, sha256.prefix_bin);
    then the record carries no warning."""
    good = {'sha256': {'prefix_bin': BL_EXE, 'prefix_lib': BL_LIB}, 'branch_head': BL_COMMIT,
            'openmc_v_prefix': bl_v_output(BL_COMMIT)}
    for label, rec, ok in (('good', good, True),
                           ('other_lib', dict(good, sha256={'prefix_bin': BL_EXE,
                                                             'prefix_lib': '3' * 64}), False),
                           ('other_head', dict(good, branch_head='6' * 40), False)):
        p = Path(tmp_path) / label / 'build_record.json'
        bsha = write_json(p, rec)
        monkeypatch.setattr(validate, 'BUILD_LINK_BUILD_RECORD_SHA256', bsha)
        k = make_v2(tmp_path, name=f'k_{label}', br={'path': str(p), 'sha256': bsha})
        path, sha = write_build_link(tmp_path, [k], name=f'bl_{label}',
                                     br={'path': str(p), 'sha256': bsha})
        if ok:
            g = tfm.load_gate_record(path, sha)
            assert g.record.refusals == [] and g.record.warnings == []
            assert g.record.checks['build_link_build_record']['values']['present'] is True
        else:
            with pytest.raises(TFMDataError) as exc:
                tfm.load_gate_record(path, sha)
            assert set(exc.value.record.refusals) == {'build_link_build_record'}


def test_load_gate_record_routes_each_kind_to_its_loader(v2k, tmp_path):
    """MD16: one gates_v2 record and one build link through
    load_gate_record: each is verified by its own loader (its own check
    names), and a gates_v2-kind record is never taken for a build link."""
    rep = P1.make(tmp_path, 'p3', seed=1)
    g3 = tfm.load_gate_record(*P1.write_gate_record(tmp_path, 'TFM-B P3', name='g3',
                                                    exports=(rep,)))
    bl = tfm.load_gate_record(*write_build_link(tmp_path, [v2k['A']]))
    assert g3.kind.startswith('gates_v2') and g3.phase == 'TFM-B P3'
    assert 'gate_record_kind' in g3.record.checks and 'build_link_kind' not in g3.record.checks
    assert bl.kind == 'tfm_c build link' and bl.phase == 'TFM-C P7b'
    assert 'build_link_kind' in bl.record.checks and 'gate_record_kind' not in bl.record.checks
    assert g3.covers_build(P1.BUILD_1) and not bl.covers_build(P1.BUILD_1)
    # a gates_v2 kind with the build link's phase is a refused gates_v2 record
    path, sha = P1.write_gate_record(tmp_path, 'TFM-C P7b', name='g_odd', gate_key='neutrality',
                                     exports=(rep,))
    with pytest.raises(TFMDataError) as exc:
        tfm.load_gate_record(path, sha)
    assert set(exc.value.record.refusals) == {'gate_record_kind'}
    # a build-link kind with a gates_v2 phase is a refused build link
    path, sha = write_build_link(tmp_path, [v2k['A']], name='bl_odd',
                                 rec_edit=lambda r, root: r.update(phase='TFM-B P3'))
    with pytest.raises(TFMDataError) as exc:
        tfm.load_gate_record(path, sha)
    assert set(exc.value.record.refusals) == {'build_link_kind'}


@pytest.fixture(scope='module')
def link_world(tmp_path_factory, v2k):
    """Two TFM-B P3 replicas (build 1) pinned by a gates_v2 record whose
    neutrality manifest names the clean base d8c9a539..., one with another
    clean base, and the build link of the version-2 kernel on A."""
    tmp = tmp_path_factory.mktemp('link')
    reps = [P1.make(tmp, 'p3', seed=s) for s in (1, 2)]
    g3 = tfm.load_gate_record(*P1.write_gate_record(tmp, 'TFM-B P3', name='g3', exports=reps,
                                                    clean_base=CLEAN_BASE_SHA))
    g3x = tfm.load_gate_record(*P1.write_gate_record(tmp, 'TFM-B P3', name='g3x', exports=reps,
                                                     clean_base=P1.OTHER_BASE))
    bl = tfm.load_gate_record(*write_build_link(tmp, [v2k['A']]))
    return {'reps': [tfm.open_artifact(r.root) for r in reps], 'g3': g3, 'g3x': g3x, 'bl': bl,
            'kernel': open_ce(v2k['A'], strict=True)}


def test_compatibility_links_the_new_kernel_only_with_both_records(link_world):
    """MD17: a version-2 kernel (build of record) binds to TFM-B P3
    replicas (P3 build) only when the gates_v2 record pins the replicas, the
    build link pins the kernel, and both cite the clean base d8c9a539...;
    either record alone, or a gates_v2 record of another clean base, leaves
    the builds unlinked (compatibility_build refused)."""
    w = link_world
    b = tfm.bind_fixed_source(w['kernel'], w['reps'], gate_records=[w['g3'], w['bl']])
    v = b.record.checks['compatibility_build']['values']
    assert v['mode'] == 'gate_records' and v['unlinked'] == []
    assert v['common_neutrality_reference'] == CLEAN_BASE_SHA
    labels = [f'{i}:{d.label}' for i, d in enumerate([w['kernel'], *w['reps']])]
    assert v['links'][labels[0]] == [str(w['bl'].path)]
    assert all(v['links'][lab] == [str(w['g3'].path)] for lab in labels[1:])
    for gates, unlinked in (([w['bl']], labels[1:]), ([w['g3']], labels[:1]), ([], labels)):
        with pytest.raises(TFMDataError) as exc:
            tfm.bind_fixed_source(w['kernel'], w['reps'], gate_records=gates)
        assert exc.value.record.refusals == ['compatibility_build']
        assert exc.value.record.checks['compatibility_build']['values']['unlinked'] == unlinked
    with pytest.raises(TFMDataError) as exc:
        tfm.bind_fixed_source(w['kernel'], w['reps'], gate_records=[w['g3x'], w['bl']])
    assert exc.value.record.refusals == ['compatibility_build']
    assert 'share no neutrality reference' in \
        exc.value.record.checks['compatibility_build']['detail']


# =================================================================== D1: the required flag

def _cli_err(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        TC.main(argv)
    return exc.value.code, capsys.readouterr().err


CLI_FLAG = [
    ('fixed-source generate', ['fixed-source', 'generate', '--exports', 'e1', '--out-dir', 'o',
                               '--particles', '10', '--batches', '2', '--seed', '7',
                               '--build-record', 'br.json']),
    ('neutrality generate', ['neutrality', 'generate', '--inputs', 'clean_base', '--source-dir',
                             's', '--out-dir', 'o']),
    ('eigen-rerun generate', ['eigen-rerun', 'generate', '--deck-dir', 'd', '--seed', '1',
                              '--reference-run-dir', 'r', '--build-record', 'br.json',
                              '--out-dir', 'o']),
    ('build-link', ['build-link', '--build-record', 'br.json', '--neutrality', 'n',
                    '--convention', 'c', '--kernels', 'k', '--out-dir', 'o']),
]


@pytest.mark.parametrize('cid,argv', CLI_FLAG, ids=[c[0] for c in CLI_FLAG])
def test_birth_inheritance_flag_is_required_without_default(cid, argv, capsys):
    """MD2: every subcommand that writes or judges the opt-in requires
    --birth-inheritance (argparse exit 2 naming the flag, before any work);
    a value outside its choices is refused the same way."""
    code, err = _cli_err(argv, capsys)
    assert code == 2
    assert 'the following arguments are required: --birth-inheritance' in err, err
    code, err = _cli_err(argv + ['--birth-inheritance', 'true'], capsys)
    assert code == 2 and "argument --birth-inheritance: invalid choice: 'true'" in err, err


def test_birth_inheritance_none_is_the_n0_choice_only(capsys):
    """'none' (the P3 build, no element) exists for neutrality generate only."""
    code, err = _cli_err(CLI_FLAG[0][1] + ['--birth-inheritance', 'none'], capsys)
    assert code == 2 and 'invalid choice' in err


def test_functions_refuse_a_missing_flag(tmp_path):
    with pytest.raises(ValueError, match='birth-inheritance'):
        TC.neutrality_generate(tmp_path, 'clean_base', tmp_path / 'o', None)
    with pytest.raises(ValueError, match='birth-inheritance'):
        TC.eigen_rerun_generate(tmp_path, 1, tmp_path, None, None, tmp_path / 'o')
    with pytest.raises(ValueError, match='birth-inheritance'):
        TC.build_link(None, tmp_path, tmp_path, None, [], tmp_path / 'o')
    for p in (tmp_path / 'o', tmp_path / 'o2'):
        assert not p.exists()


def test_ce_fs_generate_refuses_a_missing_flag_first(tmp_path):
    pytest.importorskip('h5py')
    pytest.importorskip('openmc')
    for flag in (None, 'true', 'none'):
        with pytest.raises(ValueError, match='--birth-inheritance on\\|off is required'):
            TC.ce_fs_generate([], tmp_path / 'o', particles=1, batches=1, seed=1,
                              birth_inheritance=flag, build_record=None)
    assert not (tmp_path / 'o').exists()


# =============================================================== D1: the build record and the pins

def build_record(tmp, *, exe=BL_EXE, lib=BL_LIB, head=BL_COMMIT, printed=None, element=OPT_TAG,
                 name='p7b2-build'):
    rec = {'branch_head': head, 'sha256': {'prefix_bin': exe, 'prefix_lib': lib},
           'openmc_v_prefix': bl_v_output(head if printed is None else printed),
           'opt_in': {'settings_xml_element': element, 'statepoint_attribute': element}}
    p = Path(tmp) / name / 'build_record.json'
    return p, write_json(p, rec)


def test_build_record_pins(tmp_path, monkeypatch):
    """The build record is pinned by sha256 (the tool's constant is the card's
    8356a9ce...); its prefix_bin, prefix_lib and branch_head are the pins,
    and its -v text must print the branch_head."""
    assert TC.BUILD_RECORD_SHA256 == BUILD_RECORD_SHA
    assert tuple(TC.BUILD_KEYS) == ('executable_sha256', 'libopenmc_sha256',
                                    'commit_hash_printed')
    p, sha = build_record(tmp_path)
    with pytest.raises(ValueError, match='is not the build of record'):
        TC.build_record_pins(p)
    monkeypatch.setattr(TC, 'BUILD_RECORD_SHA256', sha)
    pins = TC.build_record_pins(p)
    assert {k: pins[k] for k in TC.BUILD_KEYS} == {
        'executable_sha256': BL_EXE, 'libopenmc_sha256': BL_LIB, 'commit_hash_printed': BL_COMMIT}
    assert pins['build_record'] == {'path': str(p.resolve()), 'sha256': sha}
    assert pins['openmc_v_output'] == bl_v_output(BL_COMMIT)
    for i, kw in enumerate(({'printed': '5e' * 20}, {'printed': ''}, {'lib': ''},
                            {'element': 'birth_inheritance'})):
        q, qsha = build_record(tmp_path, name=f'bad{i}', **kw)
        monkeypatch.setattr(TC, 'BUILD_RECORD_SHA256', qsha)
        with pytest.raises(ValueError):
            TC.build_record_pins(q)
    for bad in (None, '', tmp_path / 'missing.json'):
        with pytest.raises(ValueError):
            TC.build_record_pins(bad)


def test_reference_constants_are_the_card_values():
    """The references and pins the tool and the loader carry are the card's
    (addendum G-1, G-8): every test elsewhere monkeypatches them, so they
    are compared here once (V56, V59, V60)."""
    assert TC.CLEAN_BASE_SP_SHA256 == CLEAN_BASE_SHA == validate.BUILD_LINK_CLEAN_BASE_SHA256
    assert TC.REPROV_SEED1_SP_SHA256 == REPROV_SEED1_SP
    assert TC.BORN_SP_SHA256 == BORN_SP
    assert validate.BUILD_LINK_BUILD_RECORD_SHA256 == BUILD_RECORD_SHA == TC.BUILD_RECORD_SHA256
    assert TC.P3_BUILD == {'executable_sha256': P3_EXE, 'libopenmc_sha256': P3_LIB,
                           'commit_hash_printed': P3_COMMIT}
    ni = TC.NEUTRALITY_INPUTS
    assert ni['clean_base']['reference_sha256'] == CLEAN_BASE_SHA
    assert ni['born']['reference_sha256'] == BORN_SP
    for kind, prefixes in (('clean_base', ('b849d8b8', 'ede8507b', 'c6fd0b9a', '92d40e8a')),
                           ('born', ('b849d8b8', 'ede8507b', 'c6fd0b9a', '2a85585a'))):
        got = [ni[kind]['inputs'][n] for n in P.RUN_INPUTS]
        assert all(g.startswith(pf) for g, pf in zip(got, prefixes)), kind
    assert TC.XS_SHA256.startswith('2789cb61')


FAKE_OPENMC = '''#!{python}
# fake OpenMC executable (TFM-C P7b4 tests): prints a version, and as a run
# writes one statepoint whose secondary_birth_inheritance attribute follows
# settings.xml ({salt})
import os, pathlib, sys
if '--version' in sys.argv[1:]:
    print('OpenMC version 0.16.1-dev67')
    c = os.environ.get('FAKE_OPENMC_COMMIT', '')
    if c:
        print('Commit hash: ' + c)
    print('MPI enabled:           no')
    sys.exit(0)
cwd = pathlib.Path.cwd()
text = (cwd / 'settings.xml').read_text()
attr = os.environ.get('FAKE_OPENMC_ATTR', 'flag')
if attr == 'flag':
    attr = ('1' if '<secondary_birth_inheritance>true<' in text else
            '0' if '<secondary_birth_inheritance>false<' in text else 'absent')
name = os.environ.get('FAKE_OPENMC_SP', 'statepoint.20.h5')
template = os.environ.get('FAKE_OPENMC_TEMPLATE')
if template:
    import shutil
    import h5py
    import numpy as np
    shutil.copyfile(template, cwd / name)
    with h5py.File(cwd / name, 'a') as f:
        if 'secondary_birth_inheritance' in f.attrs:
            del f.attrs['secondary_birth_inheritance']
        if attr != 'absent':
            f.attrs['secondary_birth_inheritance'] = np.int8(int(attr))
elif os.environ.get('FAKE_OPENMC_H5') == '1':
    import h5py
    import numpy as np
    with h5py.File(cwd / name, 'w') as f:
        f.attrs['version'] = np.array([18, 2], dtype=np.int32)
        if attr != 'absent':
            f.attrs['secondary_birth_inheritance'] = np.int8(int(attr))
        f.create_dataset('source_bank', data=np.zeros(4, dtype=np.float64))
else:
    (cwd / name).write_bytes(b'fake statepoint ' + attr.encode())
print('fake run done')
'''


class FakeBuild:
    """A fake executable and a stubbed ldd: binary_provenance hashes the
    script and the stub library and reads the printed commit (FAKE_OPENMC_
    COMMIT) from its --version output."""

    def __init__(self, tmp, monkeypatch, salt='a'):
        self.dir = Path(tmp) / f'fakebuild_{salt}'
        (self.dir / 'bin').mkdir(parents=True, exist_ok=True)
        (self.dir / 'lib').mkdir(exist_ok=True)
        self.exe = self.dir / 'bin' / 'openmc'
        self.exe.write_text(FAKE_OPENMC.format(python=sys.executable, salt=salt))
        self.exe.chmod(self.exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)
        self.lib = self.dir / 'lib' / 'libopenmc.so'
        self.lib.write_bytes(b'libopenmc ' + salt.encode())
        self.mp = monkeypatch
        self.commit = BL_COMMIT
        monkeypatch.setenv('FAKE_OPENMC_COMMIT', self.commit)
        self.use_lib(self.lib)

    def use_lib(self, lib):
        lib = Path(lib)
        self.mp.setattr(P, 'libopenmc', lambda binary: {
            'path': str(lib), 'sha256': sha_file(lib), 'mtime_local': P.mtime_local(lib)})

    def print_commit(self, commit):
        self.mp.setenv('FAKE_OPENMC_COMMIT', commit)

    @property
    def values(self):
        return {'executable_sha256': sha_file(self.exe), 'libopenmc_sha256': sha_file(self.lib),
                'commit_hash_printed': self.commit}


def test_build_check_hashes_what_runs(tmp_path, monkeypatch):
    """build_check: the executable sha256, the libopenmc that ldd resolves
    and the printed commit, each compared with the expected value."""
    fb = FakeBuild(tmp_path, monkeypatch)
    binary, chk = TC.build_check(str(fb.exe), fb.values)
    assert chk['equal'] is True and chk['got'] == fb.values and chk['unequal_keys'] == []
    assert binary['sha256'] == sha_file(fb.exe) and binary['commit_hash_printed'] == BL_COMMIT
    for key in TC.BUILD_KEYS:
        want = dict(fb.values, **{key: '0' * (40 if key == 'commit_hash_printed' else 64)})
        _, chk = TC.build_check(str(fb.exe), want)
        assert chk['equal'] is False and chk['unequal_keys'] == [key]
    with pytest.raises(ValueError, match='full path'):
        TC.build_check('openmc', fb.values)


def _ce_run_dir(tmp, expected, *, version=2, name='ce_run'):
    run = Path(tmp) / name
    run.mkdir(parents=True)
    for n in (*P.RUN_INPUTS, 'source.h5'):
        (run / n).write_text(f'<{n}/>\n' if n != 'materials.xml' else '<materials/>\n')
    xs = Path(tmp) / 'xs' / 'cross_sections.xml'
    xs.parent.mkdir(exist_ok=True)
    xs.write_text('<cross_sections/>\n')
    spec = {'phase': TC.CE_PHASE, 'kind': 'fixed source', 'artifact_schema_version': version,
            'expected_build': dict(expected),
            'inputs_sha256': {n: sha_file(run / n) for n in (*P.RUN_INPUTS, 'source.h5')},
            'cross_sections_expected': {'sha256': sha_file(xs)},
            'settings': {'particles': 10, 'batches': 2, 'seed': 7}}
    write_json(run / TC.CE_SPEC, spec)
    return run, xs


def _nothing_ran(run):
    return not any((run / n).exists() for n in ('run_info.json', 'run_stdout.log',
                                                 'statepoint.20.h5'))


def test_ce_fs_run_version_2_refuses_each_build_value(tmp_path, monkeypatch):
    """A version-2 spec names the build of record: run refuses another
    library with the right commit (MD3), another printed commit with the
    right library and executable (MD4), another executable with the right
    library and commit (MD32, MD33), and runs nothing; with all three right
    it runs and records the build check."""
    fb = FakeBuild(tmp_path, monkeypatch)
    monkeypatch.setenv('OMP_NUM_THREADS', '12')
    other_lib = fb.dir / 'lib' / 'libopenmc.other.so'
    other_lib.write_bytes(b'another libopenmc')
    other_exe = FakeBuild(tmp_path, monkeypatch, salt='b').exe
    fb.use_lib(fb.lib)
    cases = {'lib': lambda: fb.use_lib(other_lib), 'commit': lambda: fb.print_commit('5e' * 20),
             'exe': None}
    for what, prep in cases.items():
        run, xs = _ce_run_dir(tmp_path, fb.values, name=f'run_{what}')
        monkeypatch.setenv('OPENMC_CROSS_SECTIONS', str(xs))
        if prep is not None:
            prep()
        binary = other_exe if what == 'exe' else fb.exe
        with pytest.raises(ValueError, match='is not the build of record') as exc:
            TC.ce_fs_run(run, str(binary))
        key = {'lib': 'libopenmc_sha256', 'commit': 'commit_hash_printed',
               'exe': 'executable_sha256'}[what]
        assert f"differs in ['{key}']" in str(exc.value)
        assert _nothing_ran(run)
        fb.use_lib(fb.lib)
        fb.print_commit(BL_COMMIT)
    run, xs = _ce_run_dir(tmp_path, fb.values, name='run_ok')
    monkeypatch.setenv('OPENMC_CROSS_SECTIONS', str(xs))
    out = TC.ce_fs_run(run, str(fb.exe))
    info = read_json(out)
    assert info['returncode'] == 0 and list(info['statepoints_sha256']) == ['statepoint.20.h5']
    assert info['build_check'] == {'got': fb.values, 'expected': fb.values, 'equal': True,
                                   'spec_version': 2}
    assert info['openmc_binary']['sha256'] == fb.values['executable_sha256']


def test_ce_fs_run_version_1_keeps_the_p7_rule(tmp_path, monkeypatch):
    """A version-1 spec (p7-r1) is judged by the P7 rule: the source
    exports' libopenmc and printed commit; the executable is not part of it
    (MD33: a version-2 rule on a version-1 spec would refuse a spec that
    names no executable)."""
    fb = FakeBuild(tmp_path, monkeypatch)
    monkeypatch.setenv('OMP_NUM_THREADS', '12')
    v1 = {'libopenmc_sha256': fb.values['libopenmc_sha256'],
          'commit_hash_printed': BL_COMMIT, 'note': 'the source exports\' build'}
    other_exe = FakeBuild(tmp_path, monkeypatch, salt='c').exe
    fb.use_lib(fb.lib)
    run, xs = _ce_run_dir(tmp_path, v1, version=1, name='v1_ok')
    monkeypatch.setenv('OPENMC_CROSS_SECTIONS', str(xs))
    info = read_json(TC.ce_fs_run(run, str(other_exe)))
    assert info['build_check']['spec_version'] == 1 and info['build_check']['equal'] is True
    assert info['build_check']['got'] == {k: v1[k] for k in ('libopenmc_sha256',
                                                             'commit_hash_printed')}
    run, xs = _ce_run_dir(tmp_path, dict(v1, libopenmc_sha256='0' * 64), version=1,
                          name='v1_bad')
    with pytest.raises(ValueError, match="source exports' build"):
        TC.ce_fs_run(run, str(fb.exe))
    assert _nothing_ran(run)
    for version in (None, 3):
        run, xs = _ce_run_dir(tmp_path, fb.values, version=version, name=f'v{version}')
        with pytest.raises(ValueError, match='is not 1 or 2'):
            TC.ce_fs_run(run, str(fb.exe))
        assert _nothing_ran(run)
    run, xs = _ce_run_dir(tmp_path, fb.values, name='rel')
    with pytest.raises(ValueError, match='full path'):
        TC.ce_fs_run(run, 'openmc')
    monkeypatch.delenv('OMP_NUM_THREADS')
    with pytest.raises(ValueError, match='OMP_NUM_THREADS'):
        TC.ce_fs_run(run, str(fb.exe))
    assert _nothing_ran(run)


def test_prerun_check_adds_threads_and_library(tmp_path, monkeypatch):
    """The wrappers' pre-run check: the three build values, OMP_NUM_THREADS
    = 12 and the cross-section library sha256 (reprov's, 2789cb61...)."""
    assert TC.XS_SHA256 == '2789cb61537a56a14b555ca97f439ed14896bd6db9bfe6460e066db3c96843db'
    assert TC.RUN_THREADS == '12'
    fb = FakeBuild(tmp_path, monkeypatch)
    run, xs = _ce_run_dir(tmp_path, fb.values)
    monkeypatch.setenv('OPENMC_CROSS_SECTIONS', str(xs))
    monkeypatch.setattr(TC, 'XS_SHA256', sha_file(xs))
    monkeypatch.setenv('OMP_NUM_THREADS', '12')
    _, rec = TC.prerun_check(run, str(fb.exe), fb.values)
    assert rec['pass'] is True and rec['OMP_NUM_THREADS'] == '12'
    assert rec['cross_sections']['sha256'] == sha_file(xs)
    monkeypatch.setenv('OMP_NUM_THREADS', '6')
    assert TC.prerun_check(run, str(fb.exe), fb.values)[1]['pass'] is False
    monkeypatch.setenv('OMP_NUM_THREADS', '12')
    monkeypatch.setattr(TC, 'XS_SHA256', '0' * 64)
    assert TC.prerun_check(run, str(fb.exe), fb.values)[1]['pass'] is False
    monkeypatch.setattr(TC, 'XS_SHA256', sha_file(xs))
    assert TC.prerun_check(run, str(fb.exe), dict(fb.values, libopenmc_sha256='0' * 64))[1][
        'pass'] is False


# =================================================================== HDF5 fixtures (h5py)

def bank(n=10000, seed=0):
    rng = np.random.default_rng(seed)
    b = np.zeros(n, dtype=BANK_DTYPE)
    for f in ('x', 'y', 'z'):
        b['r'][f] = rng.uniform(-20, 20, n)
        b['u'][f] = rng.uniform(-1, 1, n)
    b['E'] = rng.uniform(1e-5, 2e7, n)
    b['wgt'] = 1.0
    b['delayed_group'] = rng.integers(0, 7, n)
    b['surf_id'] = 0
    b['particle'] = 2112                 # the PDG neutron, as the TRIGA banks hold it
    return b


def write_sp(path, *, attr=None, source_bank=None, birth_mesh_bin=False, extra=None):
    h5py = pytest.importorskip('h5py')
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as f:
        f.attrs['version'] = np.array([18, 2], dtype=np.int32)
        if attr is not None:
            f.attrs[OPT_TAG] = np.int8(attr)
        if source_bank is not None:
            f.create_dataset('source_bank', data=source_bank)
        if birth_mesh_bin:
            f.create_dataset('birth_mesh_bin', data=np.zeros(4, dtype=np.int32))
        for k, v in (extra or {}).items():
            f.create_dataset(k, data=v)
    return Path(path)


@pytest.mark.parametrize('attr,want', [(None, None), (0, False), (1, True), (2, True)])
def test_statepoint_opt_in_attribute(tmp_path, attr, want):
    sp = write_sp(tmp_path / 'sp.h5', attr=attr)
    got = TC.statepoint_opt_in(sp)
    if attr is None:
        assert got is None
        assert TC.opt_in_matches(got, 'none') is True
        assert not TC.opt_in_matches(got, 'on') and not TC.opt_in_matches(got, 'off')
    else:
        assert got == {'value': attr, 'dtype': 'int8', 'on': want}
        assert TC.opt_in_matches(got, 'on') is want and TC.opt_in_matches(got, 'off') is not want
        assert TC.opt_in_matches(got, 'none') is False


def test_r_bank_equal_banks(tmp_path):
    b = bank()
    rec = TC.r_bank(write_sp(tmp_path / 'a.h5', source_bank=b, attr=1),
                    write_sp(tmp_path / 'b.h5', source_bank=b))
    assert rec['pass'] is True and rec['stop'] is False
    assert rec['n_sites'] == [10000, 10000] and rec['itemsize'] == [84, 84]
    assert rec['fields'] == [list(BANK_DTYPE.names)] * 2
    assert rec['descr_equal'] and rec['bytes_equal']


@pytest.mark.parametrize('field', [('r', 'x'), ('u', 'z'), 'E', 'time', 'wgt', 'delayed_group',
                                   'surf_id', 'particle'])
def test_r_bank_refuses_a_bank_differing_in_one_field(tmp_path, field):
    """MD9: every file field of every site is compared (one site, one field)."""
    a = bank()
    b = a.copy()
    if isinstance(field, tuple):
        b[field[0]][field[1]][1234] = np.nextafter(b[field[0]][field[1]][1234], 1e9)
    elif b.dtype[field].kind == 'f':
        b[field][9999] = np.nextafter(b[field][9999], 1e30)
    else:
        b[field][0] = b[field][0] + 1
    rec = TC.r_bank(write_sp(tmp_path / 'a.h5', source_bank=a), write_sp(tmp_path / 'b.h5',
                                                                          source_bank=b))
    assert rec['pass'] is False and rec['bytes_equal'] is False and rec['descr_equal'] is True


def test_r_bank_refuses_another_dtype_count_or_a_birth_mesh_bin(tmp_path):
    a = bank()
    ref = write_sp(tmp_path / 'ref.h5', source_bank=a)
    # MD22: the same bytes under another descr
    other = np.dtype([(n if n != 'particle' else 'particle', BANK_DTYPE[n] if n != 'particle'
                       else np.dtype('<u4')) for n in BANK_DTYPE.names])
    same_bytes = a.view(other)
    assert same_bytes.tobytes() == a.tobytes()
    rec = TC.r_bank(write_sp(tmp_path / 'u4.h5', source_bank=same_bytes), ref)
    assert rec['pass'] is False and rec['bytes_equal'] is True and rec['descr_equal'] is False
    renamed = np.dtype([(n if n != 'wgt' else 'weight', BANK_DTYPE[n]) for n in BANK_DTYPE.names])
    rec = TC.r_bank(write_sp(tmp_path / 'ren.h5', source_bank=a.view(renamed)), ref)
    assert rec['pass'] is False and rec['descr_equal'] is False
    # MD23: 10000 sites in both
    for n in (9999, 0, 10001):
        short = bank(n)
        rec = TC.r_bank(write_sp(tmp_path / f's{n}a.h5', source_bank=short),
                        write_sp(tmp_path / f's{n}b.h5', source_bank=short))
        assert rec['pass'] is False and rec['bytes_equal'] is True, n
    # V36: the same 8 fields in another (88-byte) file type, equal in both banks
    other8 = np.dtype([(n, BANK_DTYPE[n] if n != 'particle' else np.dtype('<i8'))
                       for n in BANK_DTYPE.names])
    b8 = np.zeros(10000, dtype=other8)
    for n in BANK_DTYPE.names:
        b8[n] = a[n]
    rec = TC.r_bank(write_sp(tmp_path / 'o8a.h5', source_bank=b8),
                    write_sp(tmp_path / 'o8b.h5', source_bank=b8))
    assert rec['pass'] is False and rec['itemsize'] == [88, 88]
    assert rec['fields'] == [list(BANK_DTYPE.names)] * 2 and rec['n_sites'] == [10000, 10000]
    assert rec['descr_equal'] is True and rec['bytes_equal'] is True and rec['stop'] is False
    # a wider site type
    wide = np.zeros(10000, dtype=np.dtype(BANK_DTYPE.descr + [('extra', '<i4')]))
    rec = TC.r_bank(write_sp(tmp_path / 'w1.h5', source_bank=wide),
                    write_sp(tmp_path / 'w2.h5', source_bank=wide))
    assert rec['pass'] is False and rec['itemsize'] == [88, 88]
    # MD24: a birth_mesh_bin dataset (in either) is a stop
    for which in ('statepoint', 'reference'):
        s = write_sp(tmp_path / f'bm_{which}_s.h5', source_bank=a,
                     birth_mesh_bin=which == 'statepoint')
        r = write_sp(tmp_path / f'bm_{which}_r.h5', source_bank=a,
                     birth_mesh_bin=which == 'reference')
        rec = TC.r_bank(s, r)
        assert rec['pass'] is False and rec['stop'] is True and rec['bytes_equal'] is True
        assert rec['birth_mesh_bin_present'][which] is True
    rec = TC.r_bank(write_sp(tmp_path / 'nobank.h5'), ref)
    assert rec['pass'] is False


# ======================================================= D1 export: the CE kernel (702cac3 + P7b4)

def source_exports(tmp, seeds=(1, 2), scale=(1.0, 1.1), build=P1.BUILD_1):
    """TFM-B P3 synthetic exports as _ce_source_exports reads them: the
    pinned statepoint on disk (manifest statepoint, its sha256; run_info
    lists it), the mesh ids; seed i's time moments scaled by scale[i]; the
    second export's mesh-A births heavier in bin 9 (its dominant element is
    (9, 9), the first's (0, 0))."""
    out = []
    heavy = dict(P1.MESHES, A=dict(P1.MESHES['A'], u={**P1.MESHES['A']['u'], 9: 6.0}))
    for i, (s, f) in enumerate(zip(seeds, scale)):
        e = P1.make(tmp, 'p3', seed=s, build=build, name=f'src_seed{s}',
                    meshes=heavy if i == 1 else None)
        if f != 1.0:
            e.rewrite(P5._time_scaled(f))
        sp = Path(tmp) / f'src_seed{s}' / 'statepoint.40.h5'
        sp.write_bytes(f'source statepoint seed {s}'.encode())
        ssha = sha_file(sp)
        e.edit_linked('run_info', lambda r: r.update(statepoints_sha256={sp.name: ssha}))

        def ed(m, sp=sp, ssha=ssha):
            m.update(statepoint=str(sp), statepoint_sha256=ssha)
            for i, k in enumerate(sorted(m['meshes'])):
                m['meshes'][k]['id'] = 10 + i
        e.edit(ed)
        out.append(e)
    return out


def test_ce_source_exports_reads_and_sorts(tmp_path):
    a, b = source_exports(tmp_path, seeds=(3, 2), scale=(1.0, 1.0))
    recs = TC._ce_source_exports([a.root, b.root])
    assert [r['seed'] for r in recs] == [2, 3]
    assert recs[0]['manifest_sha256'] == b.manifest_sha
    assert recs[0]['build'] == {'libopenmc_sha256': P1.BUILD_1[0],
                                'commit_hash_printed': P1.BUILD_1[1]}


def _src_case(edit=None, rewrite=None, which=1):
    def make(tmp):
        es = source_exports(tmp)
        if edit is not None:
            es[which].edit(edit)
        if rewrite is not None:
            arr = P1.load_npz(es[which].npz)
            rewrite(arr)
            P1.save_npz(es[which].npz, arr)          # not re-pinned
        return [e.root for e in es]
    return make


SRC_REFUSALS = [
    ('producer', _src_case(edit=lambda m: m.update(phase='TFM-B P2')), 'is not'),
    ('version', _src_case(edit=lambda m: m.update(artifact_schema_version=2)), 'is not'),
    ('npz_changed', _src_case(rewrite=lambda a: a.update(k_combined_mean=np.float64(2.0))),
     'differs from its manifest'),
    ('statepoint_missing', _src_case(edit=lambda m: m.update(statepoint='/nowhere/sp.h5')),
     'is missing'),
    ('statepoint_changed', _src_case(edit=lambda m: m.update(statepoint_sha256='0' * 64)),
     'differs from the sha256'),
    ('seed_repeated', _src_case(edit=lambda m: m['budget'].update(seed=1)), 'seeds not distinct'),
    ('deck', _src_case(edit=lambda m: m.update(deck_sha256='0' * 64)), 'deck differ'),
    ('cross_sections', _src_case(edit=lambda m: m['cross_sections'].update(sha256='0' * 64)),
     'cross sections differ'),
    ('mesh_id', _src_case(edit=lambda m: m['meshes']['A'].update(id=99)), 'meshes differ'),
    ('mesh_dims', _src_case(edit=lambda m: m['meshes']['R1'].update(dims=[2, 1, 4])),
     'meshes differ'),
    ('geometry', _src_case(edit=lambda m: m['run_inputs_sha256'].update(**{
        'geometry.xml': '0' * 64})), 'geometry/materials inputs differ'),
    ('build', _src_case(edit=lambda m: m['openmc_run_binary'].update(commit_hash_printed='b' * 40)),
     'build'),
    ('no_build', _src_case(edit=lambda m: m['openmc_run_binary']['libopenmc'].update(sha256=None),
                           which=0), 'build'),
]


@pytest.mark.parametrize('cid,make,match', SRC_REFUSALS, ids=[c[0] for c in SRC_REFUSALS])
def test_ce_source_exports_refusals(tmp_path, cid, make, match):
    dirs = make(tmp_path)
    with pytest.raises(ValueError, match=match):
        TC._ce_source_exports(dirs)


def test_ce_source_exports_refuses_one_statepoint_twice_and_none(tmp_path):
    a, b = source_exports(tmp_path)
    m = a.m()
    b.edit(lambda x: x.update(statepoint=m['statepoint'], statepoint_sha256=m['statepoint_sha256']))
    with pytest.raises(ValueError, match='statepoints not distinct'):
        TC._ce_source_exports([a.root, b.root])
    with pytest.raises(ValueError, match='no source exports'):
        TC._ce_source_exports([])


class _FakeStatePoint:
    def __init__(self, path, autolink=True):
        self.runtime = {'total': 1.5, 'transport': 1.0}
        self._f = {'energy_mode': np.array(b'continuous-energy')}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _flat(stem, a):
    """OpenMC flat filter order (first filter slowest) of an exported array,
    written here: A (d, b, j) <- [MeshBorn, Mesh, Time]; M (m, d, b) <-
    [MeshBorn, Mesh, LifetimeMoment]; time_bin_moments_B (m, j) <- [Time,
    LifetimeMoment]."""
    a = np.asarray(a, dtype=float)
    if stem == 'A':
        return a.transpose(1, 0, 2).ravel()
    if stem == 'M':
        return a.transpose(2, 1, 0).ravel()
    if stem == 'time_bin_moments_B':
        return a.T.ravel()
    return a.ravel()


NXN = {'(n,2n)': 2.0 ** -7, '(n,3n)': 2.0 ** -9, '(n,4n)': 2.0 ** -11}


class CERun:
    """A synthetic CE fixed-source run directory (version 1 or 2) with its
    raw tallies; ``export(mesh)`` runs tools/tfm_c.py ce_fs_export with the
    statepoint reader stubbed by these raw tallies."""

    def __init__(self, tmp, monkeypatch, *, version, name='ce', attr=1, flag=True,
                 build=P1.BUILD_1, exe=P1.EXE_SHA, drop=((3, 4), (10, 1)), tm_edit=True,
                 sources=None, spec_edit=None):
        self.mp = monkeypatch
        self.tmp = Path(tmp)
        self.sources = sources or source_exports(self.tmp / f'{name}_sources')
        man0 = self.sources[0].m()
        self.run = self.tmp / name / 'run'
        self.run.mkdir(parents=True)
        for n in (*P.RUN_INPUTS, 'source.h5'):
            (self.run / n).write_text(f'<{n}/>\n')
        ea, eb = P1.EDGES_A.copy(), P1.EDGES_B.copy()
        meshes = {k: dict(man0['meshes'][k]) for k in ('A', 'R1')}
        self.arrays = {k: P7B3.ce_arrays(k, drop=drop if k == 'A' else ()) for k in ('A', 'R1')}
        if tm_edit:
            # per time bin j of edges B: bin 2 below its lower bound (an (n,xn)
            # secondary has tau < t), bin 4 above its upper bound
            for k in self.arrays:
                tm = self.arrays[k]['time_bin_moments_B_mean'].copy()
                h = self.arrays[k]['hist_B_mean']
                tm[1, 2] = 0.4 * h[2] * eb[2]
                tm[1, 4] = 1.25 * h[4] * eb[5]
                self.arrays[k]['time_bin_moments_B_mean'] = tm
        self.raw = {}
        for k in ('A', 'R1'):
            arr = self.arrays[k]
            self.raw[f'{k}_fs_time_elem'] = {'nu-fission': {
                s: _flat('A', arr[f'A_{s}']) for s in ('mean', 'std')}}
            self.raw[f'{k}_fs_mom_elem'] = {'nu-fission': {
                s: _flat('M', arr[f'M_{s}']) for s in ('mean', 'std')}}
        g = self.arrays['A']
        for name_, stem in (('fs_time_glob', 'hist_B'), ('fs_mom_glob', 'global_moments'),
                            ('fs_time_mom', 'time_bin_moments_B')):
            self.raw[name_] = {'nu-fission': {s: _flat(stem, g[f'{stem}_{s}'])
                                              for s in ('mean', 'std')}}
        self.raw['fs_nxn'] = {s: {'mean': np.array([v]), 'std': np.array([v / 100])}
                              for s, v in NXN.items()}
        self.meta = {'openmc_version': [0, 16, 1], 'seed': 7, 'n_particles': 1000,
                     'n_batches': 20, 'n_realizations': 20, 'run_mode': 'fixed source'}
        sp = self.run / 'statepoint.20.h5'
        if version == 2:
            write_sp(sp, attr=attr)
        else:
            sp.write_bytes(b'fake v1 statepoint')
        inputs = {n: sha_file(self.run / n) for n in (*P.RUN_INPUTS, 'source.h5')}
        self.build, self.exe = build, exe
        binary = {'path': '/opt/fake/openmc/bin/openmc', 'version': [0, 16, 1], 'sha256': exe,
                  'libopenmc': {'sha256': build[0]}, 'commit_hash_printed': build[1]}
        expected = {'executable_sha256': exe, 'libopenmc_sha256': build[0],
                    'commit_hash_printed': build[1]}
        src_sps = [e.m()['statepoint_sha256'] for e in self.sources]
        self.spec = {
            'artifact_schema_version': version, 'phase': TC.CE_PHASE, 'kind': 'fixed source',
            'meshes': meshes, 'time_edges': {'A': ea.tolist(), 'B': eb.tolist()},
            'tallies': TC.ce_fs_tallies(meshes, ['A', 'R1'], ea, eb),
            'settings': {'seed': 7, 'particles': 1000, 'batches': 20},
            'inputs_sha256': inputs, 'deck_dir': str(self.tmp / 'deck'),
            'deck_sha256': P1.DECK, 'time_edges_source': 'synthetic (P1 edges)',
            'source_file': {'path': str(self.run / 'source.h5'), 'sha256': inputs['source.h5'],
                            'statepoint_sha256': src_sps, 'time': 'all 0.0'},
            'source_exports': [{'dir': str(e.root), 'manifest_sha256': e.manifest_sha,
                                'seed': e.m()['budget']['seed']} for e in self.sources]}
        if version == 2:
            self.spec.update(secondary_birth_inheritance=flag, expected_build=dict(
                expected, build_record={'path': ABSENT_RECORD, 'sha256': BUILD_RECORD_SHA}))
        else:
            self.spec['expected_build'] = {k: expected[k] for k in ('libopenmc_sha256',
                                                                    'commit_hash_printed')}
        if spec_edit is not None:
            spec_edit(self.spec)
        write_json(self.run / TC.CE_SPEC, self.spec)
        write_json(self.run / 'run_info.json', {
            'tool': TC.CE_RUN_TOOL, 'returncode': 0, 'inputs_sha256': inputs,
            'statepoints_sha256': {sp.name: sha_file(sp)}, 'openmc_binary': binary,
            'cross_sections': {'sha256': P1.XS}, 'OMP_NUM_THREADS': '12',
            'build_check': {'got': expected, 'expected': expected, 'equal': True,
                            'spec_version': version}})
        self.calls = []

    def export(self, mesh='A', out=None):
        stub = type(sys)('openmc')
        stub.StatePoint = _FakeStatePoint
        self.mp.setitem(sys.modules, 'openmc', stub)

        def read_statepoint(sp_path, sub):
            self.calls.append(sub)
            names = set(sub['tallies'])
            return dict(self.meta), {n: self.raw[n] for n in names}, {n: 0.0 for n in names}, None
        self.mp.setattr(B, 'read_statepoint', read_statepoint)
        out = Path(out or self.run.parent / f'export_{mesh}_{len(self.calls)}')
        return TC.ce_fs_export(self.run, mesh, out), out


def _tb_expected(hb, tm, eb):
    lo, hi = eb[:-1], eb[1:]
    pos = hb > 0
    return {'TM0_vs_hist_max_rel': float(np.max(np.abs(tm[0] - hb)[pos] / hb[pos])),
            'M1_below_lower_max_rel': float(np.max(((hb * lo - tm[1]) / tm[1])[pos])),
            'M1_above_upper_max_rel': float(np.max(((tm[1] - hb * hi) / tm[1])[pos])),
            'n_bins_below_lower_bound': int(np.count_nonzero(hb * lo - tm[1] > 1e-12
                                                             * np.abs(tm[1])))}


def test_ce_fs_export_version_1_kernel(tmp_path, monkeypatch):
    """The P7 exporter (702cac3) on a synthetic version-1 run: the kernel
    arrays are the raw tallies in the exported layout; the per-time-bin
    statistics (formula and sign, here: bin 2 at 0.4 x its lower bound, bin 4
    at 1.25 x its upper bound), the secondaries (n,2n) + 2 (n,3n) + 3 (n,4n),
    containment, the eigenvalue-consistency z of the P2 definition and the
    no-kernel share of validate.bind_fixed_source on the same arrays, all
    recomputed here; only the exported mesh's tallies are read."""
    run = CERun(tmp_path, monkeypatch, version=1)
    man_path, out = run.export('A')
    man = read_json(man_path)
    assert set(run.calls[0]['tallies']) == {'A_fs_time_elem', 'A_fs_mom_elem', 'fs_time_glob',
                                            'fs_mom_glob', 'fs_time_mom', 'fs_nxn'}
    assert list(run.calls[0]['meshes']) == ['A']
    a = run.arrays['A']
    with np.load(out / TC.CE_FS_NPZ) as z:
        for k in ('A_mean', 'A_std', 'M_mean', 'M_std', 'hist_B_mean', 'global_moments_mean',
                  'time_bin_moments_B_mean', 'time_bin_moments_B_std'):
            assert np.array_equal(z[k], a[k]), k
        assert np.array_equal(z['edges_B_s'], P1.EDGES_B)
    assert man['artifact_schema_version'] == 1 and 'build_record' not in man
    assert 'secondary_birth_inheritance' not in man
    # secondaries: (n,2n) + 2 (n,3n) + 3 (n,4n), exact for these binary fractions
    sec = man['secondaries']
    assert sec['secondary_neutrons_per_source_neutron'] == \
        2.0 ** -7 + 2 * 2.0 ** -9 + 3 * 2.0 ** -11
    assert sec['reaction_rates_per_source_neutron'] == NXN
    # per time bin of edges B
    tb = man['per_time_bin_edges_B']
    want = _tb_expected(a['hist_B_mean'], a['time_bin_moments_B_mean'], P1.EDGES_B)
    for k, v in want.items():
        assert tb[k] == pytest.approx(v, rel=1e-12, abs=1e-15), k
    assert want['n_bins_below_lower_bound'] == 1 and want['M1_below_lower_max_rel'] == \
        pytest.approx(1.5, rel=1e-12)
    assert want['M1_above_upper_max_rel'] == pytest.approx(0.2, rel=1e-12)
    assert man['containment']['per_time_bin_edges_B'] == tb
    # containment (bin-midpoint moments: inside the bounds; sum A = M0)
    c = man['containment']
    assert c['pass'] is True and c['sum_A_vs_M0_le_1e-12'] is True
    assert c['per_element_edges_A']['n_nonzero'] == int(np.count_nonzero(a['M_mean'][0] > 0))
    # eigenvalue consistency: the P2 definitions, recomputed
    ems = [P1.load_npz(e.npz)['nu_fission_mom_mean'] for e in run.sources]
    M, Ms = a['M_mean'], a['M_std']

    def rsig(n1, s1, n0, s0):
        return abs(n1 / n0) * math.sqrt((s1 / n1) ** 2 + (s0 / n0) ** 2)
    hot = np.unravel_index(int(np.argmax(ems[0][0])), ems[0][0].shape)
    for name, v, s, vals in (
            ('global', M[1].sum() / M[0].sum(),
             rsig(M[1].sum(), math.sqrt((Ms[1] ** 2).sum()), M[0].sum(),
                  math.sqrt((Ms[0] ** 2).sum())), [e[1].sum() / e[0].sum() for e in ems]),
            ('dominant_element', M[1][hot] / M[0][hot],
             rsig(M[1][hot], Ms[1][hot], M[0][hot], Ms[0][hot]),
             [e[1][hot] / e[0][hot] for e in ems])):
        se = float(np.std(vals, ddof=1)) / math.sqrt(len(vals))
        z = (v - np.mean(vals)) / math.sqrt(s ** 2 + se ** 2)
        assert man['eigenvalue_consistency']['z'][name] == pytest.approx(z, rel=1e-10), name
    assert man['eigenvalue_consistency']['dominant_element_index'] == {
        'dest': int(hot[0]), 'born': int(hot[1]),
        'M0_share_lowest_seed': pytest.approx(float(ems[0][0][hot] / ems[0][0].sum()))}
    # no-kernel share: the definition of validate.bind_fixed_source, on the same arrays
    prev = man['no_kernel_share_preview']['per_source_export_seed']
    kds = tfm.open_artifact(out, strict=False)
    assert kds.key == V1_KEY and kds.checks.refusals == [], kds.checks.to_dict()['checks']
    reps = [tfm.open_artifact(e.root) for e in run.sources]
    with pytest.raises(TFMDataError) as exc:          # the dropped elements carry 2 %
        tfm.bind_fixed_source(kds, reps)
    assert exc.value.record.refusals == ['no_kernel_share']
    bound = exc.value.record.checks['no_kernel_share']['values']['share']
    m0fs = a['M_mean'][0]
    for d, em in zip(reps, ems):
        m0 = em[0]
        miss = (m0 > 0) & ~(m0fs > 0)
        assert miss.sum() == 2
        share = float(m0[miss].sum() / m0.sum())
        assert bound[d.label] == pytest.approx(share, rel=1e-14)
        assert prev[str(d.seed)]['share'] == pytest.approx(share, rel=1e-14)
        assert prev[str(d.seed)]['n_elements'] == 2
        col = m0fs.sum(axis=0) > 0
        assert prev[str(d.seed)]['share_in_columns_without_fixed_source_production'] == \
            pytest.approx(float(m0[:, ~col].sum() / m0.sum()), rel=1e-14, abs=0)
    assert man['no_kernel_share_preview']['max'] == max(v['share'] for v in prev.values())
    # R1: its own tallies only
    _, out_r1 = run.export('R1')
    assert set(run.calls[1]['tallies']) == {'R1_fs_time_elem', 'R1_fs_mom_elem', 'fs_time_glob',
                                            'fs_mom_glob', 'fs_time_mom', 'fs_nxn'}
    with np.load(out_r1 / TC.CE_FS_NPZ) as z:
        assert np.array_equal(z['A_mean'], run.arrays['R1']['A_mean'])


def test_ce_fs_export_no_kernel_share_of_a_column_without_fixed_source(tmp_path, monkeypatch):
    """A born column without any fixed-source production (every dest of born
    bin 6 dropped): the no-kernel share counts its replica production, and
    the part of it in columns without fixed-source production is that
    column's (sum over dest of born bin 6)."""
    run = CERun(tmp_path, monkeypatch, version=1, tm_edit=False,
                drop=tuple((d, 6) for d in range(12)))
    man = read_json(run.export('A')[0])
    prev = man['no_kernel_share_preview']['per_source_export_seed']
    for e in run.sources:
        m0 = P1.load_npz(e.npz)['nu_fission_mom_mean'][0]
        seed = str(e.m()['budget']['seed'])
        want = float(m0[:, 6].sum() / m0.sum())
        assert want > 0 and abs(want - float(m0[6, :].sum() / m0.sum())) > 1e-6 * want
        assert prev[seed]['share'] == pytest.approx(want, rel=1e-14)
        assert prev[seed]['share_in_columns_without_fixed_source_production'] == \
            pytest.approx(want, rel=1e-14)
        assert prev[seed]['n_elements'] == int(np.count_nonzero(m0[:, 6] > 0))


def test_ce_fs_export_refuses_changed_source_exports(tmp_path, monkeypatch):
    run = CERun(tmp_path, monkeypatch, version=1, tm_edit=False)
    run.sources[1].edit(lambda m: m.update(note='edited after generation'))
    with pytest.raises(ValueError, match='source exports changed since generation'):
        run.export('A')


def test_ce_fs_export_version_2_records_the_statepoint_attribute(tmp_path, monkeypatch):
    """Version 2: the kernel records the build record, the opt-in read from
    the statepoint (value 2 > 0: on) and the build check; it opens as a
    version-2 kernel with no refusal."""
    pytest.importorskip('h5py')
    run = CERun(tmp_path, monkeypatch, version=2, attr=2, flag=True, build=BL_BUILD, exe=BL_EXE)
    man_path, out = run.export('A')
    man = read_json(man_path)
    assert man['artifact_schema_version'] == 2
    assert man['build_record'] == {'path': ABSENT_RECORD, 'sha256': BUILD_RECORD_SHA}
    assert man['secondary_birth_inheritance'] is True
    assert man['statepoint_opt_in_attribute'] == {'value': 2, 'dtype': 'int8', 'on': True}
    assert man['build_check']['expected_build'] == {
        'executable_sha256': BL_EXE, 'libopenmc_sha256': BL_LIB, 'commit_hash_printed': BL_COMMIT}
    ds = tfm.open_artifact(out, strict=False)
    assert ds.key == V2_KEY and ds.checks.refusals == [], ds.checks.to_dict()['checks']
    run0 = CERun(tmp_path, monkeypatch, version=2, name='ce_off', attr=0, flag=False,
                 build=BL_BUILD, exe=BL_EXE)
    man0 = read_json(run0.export('A')[0])
    assert man0['secondary_birth_inheritance'] is False
    assert man0['statepoint_opt_in_attribute'] == {'value': 0, 'dtype': 'int8', 'on': False}


@pytest.mark.parametrize('cid,attr,flag,match', [
    ('attribute_0_spec_on', 0, True, 'but the spec asks for True'),
    ('attribute_1_spec_off', 1, False, 'but the spec asks for False'),
    ('attribute_absent_spec_on', None, True, 'has no secondary_birth_inheritance attribute'),
    ('attribute_absent_spec_off', None, False, 'has no secondary_birth_inheritance attribute'),
    ('spec_flag_not_bool', 1, 1, 'but the spec asks for 1'),
])
def test_ce_fs_export_version_2_refuses_the_attribute(tmp_path, monkeypatch, cid, attr, flag,
                                                      match):
    """MD5/MD6: a version-2 export refuses a statepoint whose attribute is
    absent or is not the spec's flag, before reading any tally; nothing is
    written."""
    run = CERun(tmp_path, monkeypatch, version=2, attr=attr, flag=flag, build=BL_BUILD,
                exe=BL_EXE)
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match=match):
        run.export('A', out=out)
    assert run.calls == [] and not out.exists()


def test_ce_fs_export_refuses_another_spec_version(tmp_path, monkeypatch):
    for v in (None, 3):
        run = CERun(tmp_path, monkeypatch, version=v, name=f'ce_v{v}',
                    spec_edit=lambda s: s.update(artifact_schema_version=v))
        with pytest.raises(ValueError, match='is not 1 or 2'):
            run.export('A', out=tmp_path / f'out{v}')


# ================================================================= D3: neutrality generate and run

def neutrality_inputs(tmp, name='clean_src', settings=SRC):
    d = Path(tmp) / name
    d.mkdir(parents=True)
    (d / 'geometry.xml').write_text('<geometry><cell id="1"/></geometry>\n')
    (d / 'materials.xml').write_text('<materials><material id="1"/></materials>\n')
    (d / 'settings.xml').write_text(settings)
    (d / 'tallies.xml').write_text('<tallies><tally id="1"/></tallies>\n')
    return d, {n: sha_file(d / n) for n in P.RUN_INPUTS}


@pytest.fixture
def neutral(tmp_path, monkeypatch):
    """Synthetic D3 inputs registered as the clean-base and born inputs, a
    synthetic build record pinned (its sha256 replaces the tool's constant)
    naming a fake build (FakeBuild), the library and threads of a run."""
    fb = FakeBuild(tmp_path, monkeypatch)
    src, shas = neutrality_inputs(tmp_path)
    monkeypatch.setattr(TC, 'NEUTRALITY_INPUTS', {
        'clean_base': {'inputs': shas, 'reference_sha256': 'c' * 64, 'source': str(src)},
        'born': {'inputs': shas, 'reference_sha256': 'b' * 64, 'source': str(src)}})
    br, brsha = build_record(tmp_path, exe=fb.values['executable_sha256'],
                             lib=fb.values['libopenmc_sha256'], head=BL_COMMIT)
    monkeypatch.setattr(TC, 'BUILD_RECORD_SHA256', brsha)
    xs = tmp_path / 'xs' / 'cross_sections.xml'
    xs.parent.mkdir()
    xs.write_text('<cross_sections/>\n')
    monkeypatch.setenv('OPENMC_CROSS_SECTIONS', str(xs))
    monkeypatch.setattr(TC, 'XS_SHA256', sha_file(xs))
    monkeypatch.setenv('OMP_NUM_THREADS', '12')
    monkeypatch.setenv('FAKE_OPENMC_H5', '1')
    monkeypatch.setenv('FAKE_OPENMC_SP', 'statepoint.150.h5')
    return {'fb': fb, 'src': src, 'shas': shas, 'br': br, 'brsha': brsha, 'tmp': tmp_path}


@pytest.mark.parametrize('flag', ['on', 'off'])
def test_neutrality_generate_copies_and_adds_the_line(neutral, flag):
    """D3: the four inputs copied byte for byte, then the opt-in line (the
    one-element rule against the copied settings.xml); the spec names the
    build of record from the build record and the run conditions."""
    n = neutral
    out = n['tmp'] / f'run_{flag}'
    spec = read_json(TC.neutrality_generate(n['src'], 'clean_base', out, flag, n['br']))
    for name in ('geometry.xml', 'materials.xml', 'tallies.xml'):
        assert (out / name).read_bytes() == (n['src'] / name).read_bytes()
    value = {'on': 'true', 'off': 'false'}[flag]
    assert (out / 'settings.xml').read_bytes() == with_line(SRC, opt_line(value)).encode()
    assert spec['source_inputs_sha256'] == n['shas']
    assert spec['inputs_sha256'] == {k: sha_file(out / k) for k in P.RUN_INPUTS}
    assert spec['opt_in']['pass'] is True and spec['opt_in']['src_sha256'] == n['shas'][
        'settings.xml']
    assert {k: spec['expected_build'][k] for k in TC.BUILD_KEYS} == n['fb'].values
    assert spec['expected_build']['build_record'] == {'path': str(n['br'].resolve()),
                                                      'sha256': n['brsha']}
    assert spec['run_conditions']['OMP_NUM_THREADS'] == '12'
    assert spec['birth_inheritance'] == flag and spec['inputs_kind'] == 'clean_base'


def test_neutrality_generate_none_is_the_p3_build_without_element(neutral):
    n = neutral
    out = n['tmp'] / 'run_none'
    spec = read_json(TC.neutrality_generate(n['src'], 'clean_base', out, 'none'))
    for name in P.RUN_INPUTS:
        assert (out / name).read_bytes() == (n['src'] / name).read_bytes()
    assert spec['opt_in'] is None and spec['expected_build']['build_record'] is None
    assert {k: spec['expected_build'][k] for k in TC.BUILD_KEYS} == {
        'executable_sha256': P3_EXE, 'libopenmc_sha256': P3_LIB, 'commit_hash_printed': P3_COMMIT}


def test_neutrality_generate_refusals(neutral, monkeypatch):
    """The inputs must be the expected ones; a copy that differs from its
    source is refused (MD40); 'on'/'off' need the build record."""
    n = neutral
    (n['tmp'] / 'other').mkdir()
    for name in P.RUN_INPUTS:
        shutil.copyfile(n['src'] / name, n['tmp'] / 'other' / name)
    (n['tmp'] / 'other' / 'tallies.xml').write_text('<tallies/>\n')
    with pytest.raises(ValueError, match='are not the clean_base inputs'):
        TC.neutrality_generate(n['tmp'] / 'other', 'clean_base', n['tmp'] / 'o1', 'on', n['br'])
    with pytest.raises(ValueError, match='build record is required'):
        TC.neutrality_generate(n['src'], 'clean_base', n['tmp'] / 'o2', 'on', None)
    with pytest.raises(ValueError, match='choose from'):
        TC.neutrality_generate(n['src'], 'reprov', n['tmp'] / 'o3', 'on', n['br'])
    real_copy = shutil.copyfile

    def corrupting(src, dst, *a, **kw):
        real_copy(src, dst, *a, **kw)
        if Path(dst).name == 'materials.xml':
            Path(dst).write_bytes(Path(dst).read_bytes() + b' ')
        return dst
    monkeypatch.setattr(TC.shutil, 'copyfile', corrupting)
    with pytest.raises(ValueError, match='copy of materials.xml differs'):
        TC.neutrality_generate(n['src'], 'clean_base', n['tmp'] / 'o4', 'on', n['br'])
    for d in ('o1', 'o2', 'o3', 'o4'):
        assert not (n['tmp'] / d / TC.NEUTRALITY_SPEC).exists()


def test_neutrality_run_checks_the_build_and_the_attribute(neutral, monkeypatch):
    """D3 run with the fake executable (pre-run check, the unchanged
    tools/tfm_b.py run, then the recorded binary and the statepoint
    attribute against the flag): the attribute the run wrote must be the
    flag; a 0, an absent attribute, another library at run time, or a
    failed pre-run check (threads) refuse the run; a refused pre-run check
    runs nothing."""
    pytest.importorskip('h5py')
    n = neutral
    ok = n['tmp'] / 'run_on'
    TC.neutrality_generate(n['src'], 'clean_base', ok, 'on', n['br'])
    rec = read_json(TC.neutrality_run(ok, str(n['fb'].exe)))
    assert rec['of_record'] is True and rec['attribute_matches_flag'] is True
    assert rec['opt_in_attribute'] == {'value': 1, 'dtype': 'int8', 'on': True}
    assert rec['post_run_check']['recorded'] == n['fb'].values
    assert rec['pre_run_check']['pass'] is True and rec['OMP_NUM_THREADS'] == '12'
    assert rec['files_sha256'] == {p.name: sha_file(p) for p in sorted(ok.iterdir())
                                   if p.is_file() and p.name != TC.NEUTRALITY_RUN}
    loaded = TC._neutrality_load(ok)
    assert loaded['statepoint'] == ok / 'statepoint.150.h5'
    (ok / 'summary.h5').write_bytes(b'copied back later')
    with pytest.raises(ValueError, match='files differ from the run record'):
        TC._neutrality_load(ok)
    for i, (env, match) in enumerate((('0', 'not of record'), ('absent', 'not of record'))):
        run = n['tmp'] / f'run_attr{i}'
        TC.neutrality_generate(n['src'], 'clean_base', run, 'on', n['br'])
        monkeypatch.setenv('FAKE_OPENMC_ATTR', env)
        with pytest.raises(ValueError, match=match):
            TC.neutrality_run(run, str(n['fb'].exe))
        r = read_json(run / TC.NEUTRALITY_RUN)
        assert r['of_record'] is False and r['attribute_matches_flag'] is False
        with pytest.raises(ValueError, match='not of record'):
            TC._neutrality_load(run)
    monkeypatch.delenv('FAKE_OPENMC_ATTR')
    # another library at run time than at the pre-run check
    run = n['tmp'] / 'run_swap'
    TC.neutrality_generate(n['src'], 'clean_base', run, 'off', n['br'])
    other = n['fb'].dir / 'lib' / 'libopenmc.swapped.so'
    other.write_bytes(b'swapped library')
    calls = []

    def ldd(binary):
        lib = n['fb'].lib if not calls else other
        calls.append(lib)
        return {'path': str(lib), 'sha256': sha_file(lib), 'mtime_local': P.mtime_local(lib)}
    monkeypatch.setattr(P, 'libopenmc', ldd)
    with pytest.raises(ValueError, match='not of record'):
        TC.neutrality_run(run, str(n['fb'].exe))
    r = read_json(run / TC.NEUTRALITY_RUN)
    assert r['pre_run_check']['pass'] is True and r['post_run_check']['equal'] is False
    assert r['attribute_matches_flag'] is True and r['of_record'] is False
    n['fb'].use_lib(n['fb'].lib)
    # a failed pre-run check runs nothing
    run = n['tmp'] / 'run_threads'
    TC.neutrality_generate(n['src'], 'clean_base', run, 'on', n['br'])
    monkeypatch.setenv('OMP_NUM_THREADS', '6')
    with pytest.raises(ValueError, match='pre-run check failed'):
        TC.neutrality_run(run, str(n['fb'].exe))
    assert not (run / 'run_info.json').exists() and not (run / 'statepoint.150.h5').exists()
    assert not (run / TC.NEUTRALITY_RUN).exists()


def test_neutrality_run_none_needs_no_attribute(neutral, monkeypatch):
    """N0 ('none', the P3 build): a statepoint WITH the attribute is not of
    the P3 build and is refused; without it the run is of record."""
    pytest.importorskip('h5py')
    n = neutral
    monkeypatch.setattr(TC, 'P3_BUILD', dict(n['fb'].values))
    run = n['tmp'] / 'n0'
    TC.neutrality_generate(n['src'], 'clean_base', run, 'none')
    rec = read_json(TC.neutrality_run(run, str(n['fb'].exe)))
    assert rec['of_record'] is True and rec['opt_in_attribute'] is None
    run = n['tmp'] / 'n0_attr'
    TC.neutrality_generate(n['src'], 'clean_base', run, 'none')
    monkeypatch.setenv('FAKE_OPENMC_ATTR', '0')
    with pytest.raises(ValueError, match='not of record'):
        TC.neutrality_run(run, str(n['fb'].exe))


# ================================================================ D2: the eigenvalue rerun wrapper

DECK = ROOT / 'reactors' / 'TRIGA-OpenMC_v0'
# reprov seed 1's run inputs (00runs/tfm_b_p3/2026-10-02/reprov/eig_seed1/run_info.json;
# addendum G-10: the tfm-c tools/tfm_b_p3.py generate reproduces them)
REPROV_SEED1_INPUTS = {
    'geometry.xml': 'b849d8b85592740b4d4b2a2cbf886f0e9c75f433062085def8f774e9dd5607d2',
    'materials.xml': 'ede8507b2400dbd7a732be38df9f0fb90470fc29a2b5f2d2f5fb1c3ed0ec23f8',
    'settings.xml': 'e2c3f1721ab62639e56ae51eefc2df8266fa48add5f183fbf0ea15cac5f28cb1',
    'tallies.xml': '274067e776a276144bde2dcc38deed6b49640b027de74df2fe155b0b17b3a02a'}


def reference_run(tmp, inputs=REPROV_SEED1_INPUTS, name='reprov_seed1'):
    d = Path(tmp) / name
    write_json(d / 'run_info.json', {'tool': 'tfm_b run', 'returncode': 0,
                                     'inputs_sha256': dict(inputs)})
    return d


def leaf_paths(a, b, path=()):
    """JSON leaf paths where a and b differ (written here)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += [list(path) + [k]] if (k in a) != (k in b) else leaf_paths(a[k], b[k],
                                                                               path + (k,))
        return out
    return [] if (a == b and type(a) is type(b)) else [list(path)]


@pytest.fixture
def rerun_world(neutral):
    pytest.importorskip('openmc')
    return neutral


@pytest.mark.parametrize('flag', ['on', 'off'])
def test_eigen_rerun_generate_rewrites_one_line_and_two_spec_paths(rerun_world, flag):
    """D2 steps 1-3 on the tracked TRIGA deck (seed 1): the regenerated inputs
    equal the reference run's (reprov seed 1); settings.xml gains the one
    line; tfm_b_spec.json differs from generate's (kept as
    tfm_b_spec.generate.json) in exactly inputs_sha256.settings.xml and the
    added settings_opt_in (MD39); the run directory then passes the
    unchanged tools/tfm_b.py _load_run_record (MD7)."""
    n = rerun_world
    out = n['tmp'] / f'rerun_{flag}'
    ref = reference_run(n['tmp'])
    rec = read_json(TC.eigen_rerun_generate(DECK, 1, ref, flag, n['br'], out))
    value = {'on': 'true', 'off': 'false'}[flag]
    spec0, spec1 = read_json(out / 'tfm_b_spec.generate.json'), read_json(out / B.SPEC)
    assert spec0['inputs_sha256'] == REPROV_SEED1_INPUTS
    assert leaf_paths(spec0, spec1) == [['inputs_sha256', 'settings.xml'], ['settings_opt_in']]
    final = (out / 'settings.xml').read_bytes()
    assert spec1['inputs_sha256']['settings.xml'] == sha_bytes(final)
    for name in ('geometry.xml', 'materials.xml', 'tallies.xml'):
        assert sha_file(out / name) == REPROV_SEED1_INPUTS[name]
    # the generated settings.xml, rebuilt here from the reprov record: final minus the line
    line = opt_line(value) + '\n'
    assert final.decode().count(line) == 1
    generated = final.decode().replace(line, '').encode()
    assert sha_bytes(generated) == REPROV_SEED1_INPUTS['settings.xml']
    assert TC.one_element_check(generated, final, value)['pass']
    so = spec1['settings_opt_in']
    assert (so['element'], so['value'], so['birth_inheritance']) == (OPT_TAG, value, flag)
    assert so['generated_settings_sha256'] == REPROV_SEED1_INPUTS['settings.xml']
    assert so['final_settings_sha256'] == sha_bytes(final)
    assert rec['generated_inputs_sha256'] == REPROV_SEED1_INPUTS
    assert rec['spec']['json_diff_paths'] == [['inputs_sha256', 'settings.xml'],
                                              ['settings_opt_in']]
    assert {k: rec['expected_build'][k] for k in TC.BUILD_KEYS} == n['fb'].values
    # the unchanged TFM-B loader accepts the rewritten run directory
    sp = out / 'statepoint.150.h5'
    sp.write_bytes(b'a statepoint')
    write_json(out / B.RUN_INFO, {'tool': 'tfm_b run', 'returncode': 0,
                                  'inputs_sha256': {k: sha_file(out / k) for k in P.RUN_INPUTS},
                                  'statepoints_sha256': {sp.name: sha_file(sp)}})
    info, spec, sp_path, _ = B._load_run_record(out)
    assert sp_path == sp and spec == spec1


def test_eigen_rerun_generate_refuses_other_regenerated_inputs(rerun_world):
    """MD38: regenerated inputs that differ from the reference run's
    inputs_sha256 stop the wrapper before the opt-in is added."""
    n = rerun_world
    ref = reference_run(n['tmp'], dict(REPROV_SEED1_INPUTS, **{'tallies.xml': '0' * 64}),
                        name='other_ref')
    out = n['tmp'] / 'rerun_bad'
    with pytest.raises(ValueError, match='differ from the reference run'):
        TC.eigen_rerun_generate(DECK, 1, ref, 'on', n['br'], out)
    assert not (out / TC.RERUN_GEN).exists()
    assert OPT_TAG not in (out / 'settings.xml').read_text()


def test_eigen_rerun_run_checks_the_build_and_the_attribute(rerun_world, monkeypatch):
    """D2 steps 4-6 with the fake executable: the inputs must be the
    generate record's and the spec's; the attribute must be the flag."""
    pytest.importorskip('h5py')
    n = rerun_world
    ref = reference_run(n['tmp'])
    out = n['tmp'] / 'rerun_run'
    TC.eigen_rerun_generate(DECK, 1, ref, 'on', n['br'], out)
    rec = read_json(TC.eigen_rerun_run(out, str(n['fb'].exe)))
    assert rec['of_record'] is True and rec['opt_in_attribute']['on'] is True
    assert (out / 'run_memory.json').is_file()
    bad = n['tmp'] / 'rerun_run_attr'
    TC.eigen_rerun_generate(DECK, 1, ref, 'off', n['br'], bad)
    monkeypatch.setenv('FAKE_OPENMC_ATTR', '1')
    with pytest.raises(ValueError, match='not of record'):
        TC.eigen_rerun_run(bad, str(n['fb'].exe))
    edited = n['tmp'] / 'rerun_run_edit'
    TC.eigen_rerun_generate(DECK, 1, ref, 'on', n['br'], edited)
    (edited / 'settings.xml').write_bytes((edited / 'settings.xml').read_bytes() + b'\n')
    with pytest.raises(ValueError, match='differ from the generate record'):
        TC.eigen_rerun_run(edited, str(n['fb'].exe))
    assert not (edited / 'run_info.json').exists()


# =============================================================== N2: classify (R-BANK + the table)

def n2_export(tmp, name, *, sp_bank, edit=None, h5=False):
    e = P1.make(tmp, 'p3', seed=1, name=name, h5=h5)
    if edit is not None:
        e.rewrite(edit)
    sp = write_sp(Path(tmp) / name / 'statepoint.150.h5', attr=1 if name != 'old' else None,
                  source_bank=sp_bank)
    e.edit(lambda m: m.update(statepoint=str(sp), statepoint_sha256=sha_file(sp)))
    return e, sp


def status3_mine(npz):
    out = {}
    z = P1.load_npz(npz)
    for mesh, p in (('A', ''), ('R1', 'r1_')):
        st, nu = z[f'{p}bt_column_status'], z[f'{p}bt_nu_fission_mean']
        col = nu.sum(axis=1)
        out[mesh] = (int((st == 3).sum()), float(col[st == 3].sum() / col.sum()))
    return out


def _born_shift(arr):
    """BORN: re-attribute production between born bins 0 and 1 at fixed
    (born type, dest) on mesh A, keeping every MeshBorn sum."""
    for key in ('bt_nu_fission_mean', 'nu_fission_tl_mean'):
        a = arr[key].copy()
        ax = a.ndim - 1
        a = np.moveaxis(a, ax, 0)
        s = 0.05 * a[0]
        a[0] = a[0] - s
        a[1] = a[1] + s
        arr[key] = np.moveaxis(a, 0, ax)


@pytest.fixture
def n2_world(tmp_path, monkeypatch):
    pytest.importorskip('h5py')
    b = bank(seed=11)

    def std_shift(f):
        def fn(arr):
            for k in sorted(RECORDED_STD):
                arr[k] = np.asarray(arr[k]) * f
        return fn

    old, sp_old = n2_export(tmp_path, 'old', sp_bank=b)
    off, _ = n2_export(tmp_path, 'off', sp_bank=b, edit=std_shift(1 + 5e-11))

    def on_edit(arr):
        std_shift((1 + 5e-11) * (1 - 3e-11))(arr)
        _born_shift(arr)
        st = arr['bt_column_status'].copy()
        st[P1.STATUS3] = 1                    # the status-3 column is gone with the opt-in
        arr['bt_column_status'] = st
    on, _ = n2_export(tmp_path, 'on', sp_bank=b, edit=on_edit)
    monkeypatch.setattr(TC, 'REPROV_SEED1_SP_SHA256', sha_file(sp_old))
    # classify requires the X0 record (TASK-20261124-03 P4 T8, owner "Add p7b4 tests to P4"):
    # X0 reads 'bitwise', so old is the reprov export
    x0 = tmp_path / 'x0_bitwise.json'
    write_json(x0, {'kind': 'tfm_c exporter control x0', 'reading': 'bitwise',
                    'old': {'dir': str(old.root)}, 'new': {'dir': str(tmp_path)}})
    return {'old': old, 'off': off, 'on': on, 'sp': sp_old, 'tmp': tmp_path, 'bank': b,
            'x0': x0}


def run_classify(w, out='cls', **kw):
    return read_json(TC.classify(w['old'].root, w['off'].root, w['on'].root, w['sp'],
                                 w['tmp'] / out, **kw))


def test_classify_passes_records_the_three_std_and_status3(n2_world):
    """classify on three synthetic exports (old; off = old with the three
    global-tally std arrays x (1 + 5e-11); on = off with a born
    re-attribution and the status-3 column gone): R-BANK holds, every gated
    check passes, the three keys are recorded with their class-E values in
    both arms (MD47, MD48), and the status-3 record of each export is that
    export's own (MD43)."""
    w = n2_world
    res = run_classify(w, x0=w['x0'])
    assert res['pass'] is True and res['failed'] == [] and res['r_bank_failed'] == []
    assert all(v['pass'] for v in res['r_bank'].values())
    za, zf, zn = (P1.load_npz(w[k].npz) for k in ('old', 'off', 'on'))
    assert set(res['per_key']) == set(za)
    for key in za:
        assert tool_arms(res['per_key'][key]) == n2_mine(key, za[key], zf[key], zn[key]) == \
            {'off': True, 'on': True}, key
    vals = res['reclassification']['values']
    assert set(vals) == RECORDED_STD
    for k in RECORDED_STD:
        assert vals[k]['off_vs_old'] == pytest.approx(e_val(zf[k], za[k]), rel=1e-12)
        assert vals[k]['on_vs_off'] == pytest.approx(e_val(zn[k], zf[k]), rel=1e-12)
        assert vals[k]['off_vs_old'] > 1e-12 and vals[k]['on_vs_off'] > 1e-12
        rows = [t for t in res['table'] if t['key'] == k]
        assert len(rows) == 2 and all(not t['gated'] and t['class'] == 'R' for t in rows)
    assert res['reclassification']['original_class'] == 'E'
    assert res['n_gated'] == sum(1 for t in res['table'] if t['gated']) == res['n_gated_passing']
    for k in ('old', 'off', 'on'):
        mine = status3_mine(w[k].npz)
        for mesh in ('A', 'R1'):
            got = res['status3'][k][mesh]
            assert (got['n_status3_columns'], got['production_share']) == \
                (mine[mesh][0], pytest.approx(mine[mesh][1], rel=1e-12, abs=0))
    assert status3_mine(w['on'].npz)['A'][0] == status3_mine(w['off'].npz)['A'][0] - 1


def test_classify_refuses_unclassified_or_unmatched_keys(n2_world):
    """MD42: an npz key outside the table refuses the comparison (no silent
    skip); so do key sets that differ between the exports."""
    w = n2_world
    for e in (w['old'], w['off'], w['on']):
        e.rewrite(lambda a: a.update(r2_nu_fission_mean=np.ones(3)))
    with pytest.raises(ValueError, match='outside the classification table'):
        run_classify(w, out='c1', x0=w['x0'])
    w['on'].rewrite(lambda a: a.pop('r2_nu_fission_mean'))
    with pytest.raises(ValueError, match='npz keys differ'):
        run_classify(w, out='c2', x0=w['x0'])
    assert not (w['tmp'] / 'c1').exists() and not (w['tmp'] / 'c2').exists()


def test_classify_fails_on_a_dgb_difference_or_a_bank(n2_world):
    w = n2_world
    w['off'].rewrite(lambda a: a.update(bt_nu_fission_mean=_mutate(a['bt_nu_fission_mean'],
                                                                   (6, 1, 1), 1e-15)))
    w['on'].rewrite(lambda a: a.update(bt_nu_fission_mean=_mutate(a['bt_nu_fission_mean'],
                                                                  (6, 1, 1), 1e-15)))
    res = run_classify(w, out='c_dgb', x0=w['x0'])
    assert res['pass'] is False
    assert res['failed'] == ['bt_nu_fission_mean: off_vs_old: E per born-type slice and whole']
    # a bank that differs in one byte: off vs the reference fails (the on-vs-off
    # bank, equal to off's, passes)
    b2 = w['bank'].copy()
    b2['particle'][17] = 1
    for k in ('off', 'on'):
        sp = write_sp(w['tmp'] / f'b_{k}.h5', attr=1, source_bank=b2)
        w[k].edit(lambda m, sp=sp: m.update(statepoint=str(sp), statepoint_sha256=sha_file(sp)))
    res = run_classify(w, out='c_bank', x0=w['x0'])
    assert res['pass'] is False and res['r_bank_failed'] == ['off vs reference (a82e2592)']
    assert res['r_bank']['on vs off']['pass'] is True
    assert res['r_bank']['on vs reference (recorded)']['pass'] is False


def test_classify_follows_the_x0_reading(n2_world):
    """old must be the reprov export when X0 reads 'bitwise' and the X0
    re-export when it reads 'E'; 'beyond' stops."""
    w = n2_world
    old, other = str(w['old'].root), str(w['tmp'])
    for i, (reading, old_dir, new_dir, ok) in enumerate((
            ('bitwise', old, other, True), ('E', other, old, True), ('E', old, other, False),
            ('bitwise', other, old, False), ('beyond', old, old, False))):
        x0 = w['tmp'] / f'x0_{i}.json'
        write_json(x0, {'kind': 'tfm_c exporter control x0', 'reading': reading,
                        'old': {'dir': old_dir}, 'new': {'dir': new_dir}})
        if ok:
            assert run_classify(w, out=f'cx{i}', x0=x0)['x0']['sha256'] == sha_file(x0)
        else:
            with pytest.raises(ValueError):
                run_classify(w, out=f'cx{i}', x0=x0)
    # the reference statepoint is pinned (reprov seed 1, a82e2592...; patched here)
    with pytest.raises(ValueError, match=f'sha256 [0-9a-f]{{64}} is not {sha_file(w["sp"])}'):
        TC.classify(w['old'].root, w['off'].root, w['on'].root, write_sp(w['tmp'] / 'x.h5'),
                    w['tmp'] / 'c_ref', x0=w['x0'])
    assert TC.REPROV_SEED1_SP_SHA256 != REPROV_SEED1_SP


# =================================================================== X0: compare-exports

@pytest.fixture
def x0_pair(tmp_path):
    pytest.importorskip('h5py')
    a = P1.make(tmp_path, 'p3', seed=1, name='reprov', h5=True)
    b = P1.make(tmp_path, 'p3', seed=1, name='x0', h5=True)
    return a, b, tmp_path


def _x0(a, b, tmp, out):
    return read_json(TC.compare_exports(b.root, a.root, tmp / out))


def test_x0_reads_bitwise_only_for_equal_dtype_shape_and_bytes(x0_pair):
    """MD41: 'bitwise' needs every npz and h5 array equal in dtype, shape and
    bytes; a float32 copy with the same values, an int32 descriptor or a
    1-ulp change is 'E' (old = X0, QD4); 1e-9 or a missing key is 'beyond'."""
    a, b, tmp = x0_pair
    r = _x0(a, b, tmp, 'same')
    assert r['reading'] == 'bitwise' and r['all_arrays_bitwise'] is True and r['worst_E'] == 0.0
    assert r['old_for_n2_n3'] == 'the reference export (old dir)'
    cases = [('float32', lambda z: z.update(inverse_velocity_mean=np.full_like(
        z['inverse_velocity_mean'], 0.5).astype(np.float32)), None, 'E'),
             ('int32', lambda z: z.update(mesh_dims=z['mesh_dims'].astype(np.int32)), None, 'E'),
             ('one_ulp', lambda z: z.update(
                 k_combined_mean=np.nextafter(z['k_combined_mean'], 2.0)), None, 'E'),
             ('1e-9', lambda z: z.update(k_combined_mean=z['k_combined_mean'] * (1 + 1e-9)), None,
              'beyond'),
             ('missing', lambda z: z.pop('decay_rate_std'), None, 'beyond')]
    for cid, fn, _, want in cases:
        b2 = P1.make(tmp, 'p3', seed=1, name=f'x0_{cid}', h5=True)
        ref = P1.make(tmp, 'p3', seed=1, name=f'ref_{cid}', h5=True)
        if cid == 'float32':          # the reference holds the same values in float64
            ref.rewrite(lambda z: z.update(inverse_velocity_mean=np.full_like(
                z['inverse_velocity_mean'], 0.5)))
        b2.rewrite(fn)
        r = _x0(ref, b2, tmp, f'out_{cid}')
        assert r['reading'] == want, (cid, r['worst_E'])
        assert r['all_arrays_bitwise'] is False
        per = r['files'][B.NPZ]['arrays']
        assert any(not v['bitwise'] for v in per.values())
        if want == 'E':
            assert r['old_for_n2_n3'] == 'the new export (QD4: X0 is old), both recorded'
        else:
            assert r['old_for_n2_n3'] is None


# ============================================================== N3: the convention measurement (d)

N3_TIME = {1: 1.0, 2: 1.08, 3: 0.95, 4: 1.12, 5: 1.03}


def n3_export(tmp, name, seed, time_scale, *, clock=1.0, meshes_seed=None):
    """A TFM-B P3 synthetic export (P1 builders, physical M2) whose
    production (mesh-A bin 10, R1 bin 5) depends on ``meshes_seed`` (so k
    varies over the replicas) and whose time moments and IFP time numerator
    are scaled by ``time_scale`` x ``clock``."""
    ms = meshes_seed or seed
    meshes = dict(P1.MESHES,
                  A=dict(P1.MESHES['A'], u={**P1.MESHES['A']['u'], 10: 0.25 + 0.03 * (ms - 1)}),
                  R1=dict(P1.MESHES['R1'], u={**P1.MESHES['R1']['u'], 5: 1.0 + 0.05 * (ms - 1)}))
    e = P1.make(tmp, 'p3', seed=seed, name=name, meshes=meshes)
    e.rewrite(P1._physical_m2())
    f = time_scale * clock
    if f != 1.0:
        e.rewrite(P5._time_scaled(f))
        e.rewrite(lambda a: a.update(ifp_time_num_mean=np.float64(a['ifp_time_num_mean'] * f)))
    return e


def p1_record(export_dir, out, *, refuse=False):
    """The P1 record of one export: python -m msrnoise.tfm in process; with
    refuse=True its check record is rewritten as a refusal (re-pinned)."""
    assert validate.main([str(export_dir), '--output-dir', str(out)]) == 0
    if refuse:
        rec = read_json(out / 'check_record.json')
        rec['refused'] = True
        rec['artifacts'][0]['refusals'] = ['kernel_containment']
        sha = write_json(out / 'check_record.json', rec)
        man = read_json(out / 'manifest.json')
        man.update(check_record_sha256=sha, refused=True)
        write_json(out / 'manifest.json', man)
    return out


@pytest.fixture(scope='module')
def n3_world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('n3')
    reps = [n3_export(tmp, f'rep{s}', s, N3_TIME[s]) for s in range(1, 6)]
    exps = {'clock': n3_export(tmp, 'clock', 1, 1.0, clock=1 + 2e-4),
            'clock2': n3_export(tmp, 'clock2', 1, 1.0, clock=1 + 3e-4),
            'far': n3_export(tmp, 'far', 1, 1.0, clock=1.5)}
    p1 = {k: p1_record(e.root, tmp / f'p1_{k}') for k, e in exps.items()}
    p1['clock2_refused'] = p1_record(exps['clock2'].root, tmp / 'p1_clock2_refused', refuse=True)
    recs = tmp / 'records'
    write_json(recs / 'x0.json', {'kind': 'tfm_c exporter control x0', 'reading': 'bitwise',
                                  'old': {'dir': str(reps[0].root)},
                                  'new': {'dir': str(tmp / 'x0_export')}})
    write_json(recs / 'n0' / 'n0.json', {'kind': 'tfm_c neutrality n0', 'pass': True})
    write_json(recs / 'neutrality' / 'manifest.json', {'kind': 'tfm_c neutrality', 'pass': True})
    # the K fields and scalars of every export, computed here with msrnoise.tfm
    mine = {}
    for label, e in [(f'rep{i}', r) for i, r in enumerate(reps)] + list(exps.items()):
        ds = tfm.open_artifact(e.root)
        z = P1.load_npz(e.npz)
        for mesh in ('A', 'R1'):
            op = tfm.build_operator(ds, mesh, grouping='pooled', normalization='critical',
                                    kernel_policy='two_moment', delayed_kernel='element',
                                    shape_moments=None, absorption_kernel='two_moment')
            par = op.parameters()
            resp = tfm.solve(op, tfm.REPORTING_OMEGA,
                             [tfm.ProductionScalingMode(label='nu'), tfm.SourceMode(label='src')],
                             [tfm.Detector('births', label='births'),
                              tfm.Detector('production', label='production')])
            mine[(label, mesh)] = {
                'K': np.asarray(resp.K, dtype=complex),
                'k_TFM': float(op.k), 'beta_p3': float(par['p3']['beta']),
                'Lambda_TFM_p3_s': float(par['p3']['Lambda_TFM_s']),
                'Lambda_c_op_s': float(par['operator']['Lambda_c_s']),
                'Lambda_IFP_s': float(z['ifp_time_num_mean']) / (
                    float(z['ifp_denom_mean']) * float(z['k_combined_mean']))}
    return {'tmp': tmp, 'reps': reps, 'exps': exps, 'p1': p1, 'recs': recs, 'mine': mine}


def run_convention(w, off, on, *, p1_on=None, out, old=None, replicas=None, cls_dirs=None):
    dirs = {'old': old or w['reps'][0].root, 'off': w['exps'][off].root,
            'on': w['exps'][on].root}
    cls = w['tmp'] / f'cls_{out}' / 'classification.json'
    write_json(cls, {'kind': 'tfm_c n2 classification', 'pass': True, 'failed': [],
                     'exports': {k: {'dir': str(Path(d).resolve()),
                                     'manifest_sha256': sha_file(Path(d) / 'manifest.json')}
                                 for k, d in (cls_dirs or dirs).items()}, 'r_bank': {},
                     'status3': {}, 'table': []})
    reps = replicas if replicas is not None else [r.root for r in w['reps']]
    path = TC.convention(dirs['old'], dirs['off'], dirs['on'], reps,
                         w['p1'][off], w['p1'][p1_on or on], w['recs'] / 'x0.json',
                         w['recs'] / 'n0', w['recs'] / 'neutrality', cls, w['tmp'] / out)
    man = read_json(path)
    with np.load(w['tmp'] / out / 'convention_arrays.npz') as z:
        arrays = {k: z[k] for k in z.files}
    return man, arrays


def n3_mine(w, off, on):
    """The rule re-derived here: Delta = Q(arm) - Q(old) per mesh; se the
    five-replica standard error (scalars: sd ddof 1 / sqrt 5; K: complex);
    the arm passes iff every |Delta|/se <= 0.1 (0/0 = 0)."""
    def ratio(d, se):
        d, se = np.abs(np.asarray(d)), np.asarray(se, dtype=float)
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(se > 0, d / np.where(se > 0, se, 1), np.where(d > 0, np.inf, 0.0))
    out = {}
    for mesh in ('A', 'R1'):
        m = {lab: w['mine'][(lab, mesh)] for lab in [f'rep{i}' for i in range(5)] + [off, on]}
        kr = np.stack([m[f'rep{i}']['K'] for i in range(5)])
        kbar = kr.mean(axis=0)
        se_k = np.sqrt((np.abs(kr - kbar) ** 2).sum(axis=0) / (5 * 4))
        res = {'K_se': se_k, 'K_replicas': kr}
        for arm, lab in (('off', off), ('on', on)):
            res[f'K_ratio_{arm}'] = ratio(m[lab]['K'] - m['rep0']['K'], se_k)
            for q in TC.N3_SCALARS:
                vals = np.array([m[f'rep{i}'][q] for i in range(5)])
                se = float(np.std(vals, ddof=1) / math.sqrt(5))
                res[f'{q}_se'] = se
                res[f'{q}_ratio_{arm}'] = float(ratio(m[lab][q] - m['rep0'][q], se))
        res['pass_on'] = bool(np.all(res['K_ratio_on'] <= 0.1) and all(
            res[f'{q}_ratio_on'] <= 0.1 for q in TC.N3_SCALARS))
        res['pass_off'] = bool(np.all(res['K_ratio_off'] <= 0.1) and all(
            res[f'{q}_ratio_off'] <= 0.1 for q in TC.N3_SCALARS))
        out[mesh] = res
    return out


def _check_against_mine(man, arrays, mine):
    for mesh in ('A', 'R1'):
        mm = mine[mesh]
        assert np.allclose(arrays[f'{mesh}_K_replicas'], mm['K_replicas'], rtol=1e-12, atol=0)
        assert np.allclose(arrays[f'{mesh}_K_se'], mm['K_se'], rtol=1e-10, atol=0)
        for arm in ('on', 'off'):
            r, want = arrays[f'{mesh}_ratio_{arm}'], mm[f'K_ratio_{arm}']
            fin = np.isfinite(want)
            assert np.array_equal(fin, np.isfinite(r))
            assert np.allclose(r[fin], want[fin], rtol=1e-8, atol=1e-12)
            assert man['table'][mesh]['K'][arm]['pass'] is bool(np.all(want <= 0.1))
        for q in TC.N3_SCALARS:
            row = man['table'][mesh]['scalars'][q]
            assert row['se'] == pytest.approx(mm[f'{q}_se'], rel=1e-10, abs=1e-300)
            for arm in ('on', 'off'):
                want = mm[f'{q}_ratio_{arm}']
                if math.isfinite(want):
                    assert row[f'ratio_{arm}'] == pytest.approx(want, rel=1e-8, abs=1e-12), \
                        (mesh, q)
                else:
                    assert row[f'ratio_{arm}'] == math.inf
                assert row[f'pass_{arm}'] is (want <= 0.1)


def test_n3_rule_stands_on_a_clock_size_delta(n3_world):
    """off and on differ from old by a clock-size time shift (2e-4, 3e-4 of
    the moments): every |Delta|/se << 0.1, the verdict is "P3/P5 stand";
    the record's K replicas, se, ratios and scalar se equal the values
    computed here (MD30: the complex se, ddof 1)."""
    w = n3_world
    man, arrays = run_convention(w, 'clock', 'clock2', out='stand')
    mine = n3_mine(w, 'clock', 'clock2')
    assert mine['A']['pass_on'] and mine['R1']['pass_on']
    worst = max(float(mine[m]['K_ratio_on'].max()) for m in ('A', 'R1'))
    assert 1e-4 < worst < 0.05, worst                     # far from the 0.1 rule, not zero
    assert man['verdict'] == 'P3/P5 stand' and man['failed'] == []
    _check_against_mine(man, arrays, mine)
    assert man['p1_checks']['on']['pass'] is True and man['p1_checks']['off']['pass'] is True
    assert man['x0']['reading'] == 'bitwise'
    assert man['configuration']['fixed_source_binding'] is None


def test_n3_rule_judges_the_opt_in_on_arm(n3_world):
    """Q5 (MD29): the on arm alone decides. on = old with its time moments
    x 1.5 fails the rule ("rerun", failures on the on arm only); the same
    export as the off arm (the clock alone, reported) leaves "P3/P5 stand"."""
    w = n3_world
    man, arrays = run_convention(w, 'clock', 'far', out='rerun')
    mine = n3_mine(w, 'clock', 'far')
    assert not mine['A']['pass_on'] and not mine['R1']['pass_on']
    assert man['verdict'] == 'rerun' and man['failed']
    assert all(f.startswith(('A: ', 'R1: ')) for f in man['failed'])
    assert any(f.startswith('A: K:') for f in man['failed'])
    _check_against_mine(man, arrays, mine)
    man2, arrays2 = run_convention(w, 'far', 'clock', out='swapped')
    mine2 = n3_mine(w, 'far', 'clock')
    assert not mine2['A']['pass_off'] and mine2['A']['pass_on'] and mine2['R1']['pass_on']
    assert man2['verdict'] == 'P3/P5 stand' and man2['failed'] == []
    assert man2['table']['A']['K']['off']['pass'] is False
    _check_against_mine(man2, arrays2, mine2)


def test_n3_rule_fails_on_a_p1_refusal_of_the_on_export(n3_world):
    """MD31: a P1 check of the rerun (on) export that refuses makes the
    verdict "rerun" even when every Delta passes."""
    w = n3_world
    man, _ = run_convention(w, 'clock', 'clock2', p1_on='clock2_refused', out='p1refused')
    assert man['p1_checks']['on']['pass'] is False and man['p1_checks']['on']['refused'] is True
    assert man['verdict'] == 'rerun'
    assert man['failed'] == ['the P1 check of the on export refuses']


def test_n3_refusals(n3_world):
    """The record needs the five reprov replicas, old as X0 reads it (the
    reprov export for 'bitwise') and the N2 record of these three exports;
    nothing is written otherwise."""
    w = n3_world
    with pytest.raises(ValueError, match='the reprov set has 5'):
        run_convention(w, 'clock', 'clock2', out='r4', replicas=[r.root for r in w['reps'][:4]])
    with pytest.raises(ValueError, match='X0 reading'):
        run_convention(w, 'clock', 'clock2', out='r_old', old=w['reps'][1].root)
    with pytest.raises(ValueError, match='the N2 record classified another off export'):
        run_convention(w, 'clock', 'clock2', out='r_cls', cls_dirs={
            'old': w['reps'][0].root, 'off': w['exps']['far'].root,
            'on': w['exps']['clock2'].root})
    for out in ('r4', 'r_old', 'r_cls'):
        assert not (w['tmp'] / out / 'manifest.json').exists()


def test_n3_ratio_definition():
    """|Delta| / se elementwise, 0 where both are 0, inf where se = 0 < |Delta|."""
    got = TC._n3_ratio(np.array([3e-3 + 4e-3j, 0.0, 1e-9, -2.0]), np.array([0.05, 0.0, 0.0, 4.0]))
    assert got[0] == pytest.approx(0.1, rel=1e-12)
    assert got[1] == 0.0 and got[2] == math.inf and got[3] == pytest.approx(0.5)
    assert TC.N3_SE_FACTOR == 0.1 and TC.N3_VERDICTS == ('P3/P5 stand', 'rerun')


# =============================================================== real data (00runs; skipped in CI)

real = pytest.mark.skipif(REAL is None, reason='real P7b4 run records not present or unreadable '
                                               '(00runs: 00runs/tfm_c/2026-10-09/p7b4-r1)')
FULL = os.environ.get('MSRNOISE_P7B4_N3_FULL') == '1'


def _need(*names):
    """Skip unless the real-data root and these module paths exist (no
    path is built from a None root)."""
    paths = [globals()[n] for n in names]
    if REAL is None or not all(p is not None and readable(p) for p in paths):
        pytest.skip('real P7b4 run records not present or unreadable (00runs)')


def _rec(name):
    _need('P7B4_R1')
    return P7B4_R1 / 'records' / name


@real
def test_real_d3_manifest_reference_and_commit():
    """The D3 neutrality manifest of record, read by _neutrality_reference as
    the build link reads it: the clean-base reference d8c9a539... and the
    printed commit 407ddfefc..., with the build of record's binary values."""
    p = _rec('neutrality') / 'manifest.json'
    rec = validate.CheckRecord({'kind': 'test'})
    ref, vals = validate._neutrality_reference(
        rec, {'manifest': {'path': str(p), 'sha256': sha_file(p)}}, [(NEW_LIB, NEW_COMMIT)],
        p.parent)
    assert ref == CLEAN_BASE_SHA and vals['commit_printed'] == NEW_COMMIT
    assert rec.checks['gate_record_neutrality_reference']['status'] == 'pass'
    m = read_json(p)
    assert m['kind'] == 'tfm_c neutrality' and m['pass'] is True and m['n1_pass'] is True
    b = m['binary']
    assert (b['executable_sha256'], b['libopenmc_sha256'], b['build_record_sha256']) == (
        NEW_EXE, NEW_LIB, BUILD_RECORD_SHA)
    assert m['n0']['pass'] is True and read_json(_rec('n0') / 'n0.json')['run'][
        'OMP_NUM_THREADS'] == '12'


@real
def test_real_build_record_pins():
    _need('P7B4_R1', 'REAL_BUILD_RECORD')
    assert sha_file(REAL_BUILD_RECORD) == BUILD_RECORD_SHA
    pins = TC.build_record_pins(REAL_BUILD_RECORD)
    assert {k: pins[k] for k in TC.BUILD_KEYS} == {
        'executable_sha256': NEW_EXE, 'libopenmc_sha256': NEW_LIB,
        'commit_hash_printed': NEW_COMMIT}


@real
def test_real_build_link_over_the_records_of_record(tmp_path):
    """A build link citing the real D3 manifest, D4 record and build record,
    pinning a synthetic version-2 kernel of the build of record, loads with
    no refusal and no warning (the build record on disk names the build)."""
    _need('P7B4_R1', 'REAL_BUILD_RECORD')
    br = {'path': str(REAL_BUILD_RECORD), 'sha256': BUILD_RECORD_SHA}
    k = make_v2(tmp_path, name='k_real', build=(NEW_LIB, NEW_COMMIT), exe=NEW_EXE, br=br)
    npath, cpath = _rec('neutrality') / 'manifest.json', _rec('convention') / 'manifest.json'
    rec = {'artifact_schema_version': 1, 'kind': 'tfm_c build link', 'phase': 'TFM-C P7b',
           'build_record': br,
           'build': {'libopenmc_sha256': NEW_LIB, 'commit_printed': NEW_COMMIT,
                     'executable_sha256': NEW_EXE},
           'neutrality': {'path': str(npath), 'sha256': sha_file(npath), 'pass': True},
           'reference_clean_base': {'statepoint_sha256': CLEAN_BASE_SHA},
           'convention': {'path': str(cpath), 'sha256': sha_file(cpath),
                          'verdict': 'P3/P5 stand'},
           'secondary_birth_inheritance': True, 'kernels': {k.manifest_sha: str(k.root)}}
    path = tmp_path / 'bl' / 'manifest.json'
    g = tfm.load_gate_record(path, write_json(path, rec))
    assert g.record.refusals == [] and g.record.warnings == []
    assert g.builds == [(NEW_LIB, NEW_COMMIT)] and g.neutrality_reference == CLEAN_BASE_SHA


def _ifp(sp):
    """k_combined mean and the unfiltered IFP tally means of a statepoint
    (h5py, written here)."""
    import h5py
    with h5py.File(sp, 'r') as f:
        k = float(f['k_combined'][()][0])
        for name in f['tallies']:
            g = f['tallies'][name]
            if not name.startswith('tally ') or int(g['n_filters'][()]) != 0:
                continue
            scores = [s.decode() for s in g['score_bins'][()]]
            if 'ifp-denominator' in scores:
                n = int(g['n_realizations'][()])
                res = g['results'][()]
                return k, {s: float(res[0, j, 0]) / n for j, s in enumerate(scores)}
    raise AssertionError(f'{sp}: no IFP tally')


def _bank(sp):
    import h5py
    with h5py.File(sp, 'r') as f:
        b = f['source_bank'][()]
        return b, ('birth_mesh_bin' in f), (f.attrs[OPT_TAG].item() if OPT_TAG in f.attrs
                                             else None)


@real
def test_real_n1_rederived_from_the_statepoints():
    """N1 from the four new-build statepoints and the two references, read
    here: banks bitwise equal to the clean base (dtype and bytes, no
    birth_mesh_bin), k and the IFP denominator and beta numerator equal to
    1e-12, 0 <= Lambda(new)/Lambda(ref) - 1 <= 1e-4 (about 1.38e-8), the
    attribute equal to each run's flag."""
    man = read_json(_rec('neutrality') / 'manifest.json')
    pytest.importorskip('h5py')
    cb = Path(man['reference_clean_base']['statepoint'])
    born = Path(man['reference_born']['statepoint'])
    if not (readable_file(cb) and readable_file(born)):
        pytest.skip('reference statepoints absent or unreadable')
    b0, bm0, a0 = _bank(cb)
    assert b0.dtype == BANK_DTYPE and b0.shape == (10000,) and not bm0 and a0 is None
    for name, run in man['runs'].items():
        sp = Path(run['dir']) / 'statepoint.150.h5'
        b, bm, attr = _bank(sp)
        assert b.dtype.descr == b0.dtype.descr and b.tobytes() == b0.tobytes() and not bm, name
        assert attr == (1 if name.endswith('_on') else 0), name
        ref = cb if name.startswith('clean') else born
        (k, ifp), (kr, ifpr) = _ifp(sp), _ifp(ref)
        assert abs(k / kr - 1) <= 1e-12
        for s in ('ifp-denominator', 'ifp-beta-numerator'):
            assert abs(ifp[s] / ifpr[s] - 1) <= 1e-12, (name, s)
        lam = ifp['ifp-time-numerator'] / (ifp['ifp-denominator'] * k)
        lamr = ifpr['ifp-time-numerator'] / (ifpr['ifp-denominator'] * kr)
        r = lam / lamr - 1
        assert -1e-12 <= r <= 1e-4 and r == pytest.approx(1.3758e-8, rel=1e-3), (name, r)
        assert man['checks'][name]['Lambda']['value'] == pytest.approx(r, rel=1e-9)


def _real_exports():
    c = read_json(_rec('classification_r2') / 'classification.json')    # skips without 00runs
    dirs = {k: Path(v['dir']) for k, v in c['exports'].items()}
    if not all(readable_file(d / 'tfm_b_matrices.npz') for d in dirs.values()):
        pytest.skip('N2 exports absent or unreadable')
    return c, dirs


@real
def test_real_r_bank_of_the_n2_reruns():
    """R-BANK of the seed-1 reruns: off against reprov seed 1 (a82e2592...)
    and on against off, read here; the attributes are the flags."""
    c, _ = _real_exports()
    pytest.importorskip('h5py')
    sps = {k: Path(v['statepoint']) for k, v in c['exports'].items()}
    if not all(readable_file(p) for p in sps.values()):
        pytest.skip('N2 statepoints absent or unreadable')
    banks = {k: _bank(p) for k, p in sps.items()}
    assert c['exports']['old']['statepoint_sha256'] == REPROV_SEED1_SP
    for a, b in (('off', 'old'), ('on', 'off')):
        (x, bx, _), (y, by, _) = banks[a], banks[b]
        assert x.dtype == BANK_DTYPE == y.dtype and x.shape == y.shape == (10000,)
        assert x.tobytes() == y.tobytes() and not bx and not by
    assert [banks[k][2] for k in ('old', 'off', 'on')] == [None, 0, 1]


@real
def test_real_n2_rederived_from_the_exports():
    """N2 from the three exports of record with the classifier written here
    (n2_mine): with the owner's reclassification every key passes both arms
    (the record's pass, 138 gated checks); under the preregistered rule
    (the three std arrays E) exactly those three keys fail, in both arms (the
    first record's six failures), with the recorded values."""
    c, dirs = _real_exports()
    c1 = read_json(_rec('classification') / 'classification.json')
    for k, d in dirs.items():
        assert sha_file(d / 'tfm_b_matrices.npz') == c['exports'][k]['npz_sha256'], k
    zs = {k: np.load(d / 'tfm_b_matrices.npz') for k, d in dirs.items()}
    try:
        keys = set(zs['old'].files)
        assert keys == set(zs['off'].files) == set(zs['on'].files) == set(c['per_key'])
        assert all(split_key(k)[0] is not None for k in keys)
        prereg_fail = set()
        for key in sorted(keys):
            old, off, on = (zs[s][key] for s in ('old', 'off', 'on'))
            mine = n2_mine(key, old, off, on)
            assert mine == {'off': True, 'on': True}, key
            assert tool_arms(c['per_key'][key]) == mine, key
            if key in RECORDED_STD:
                for arm, (a, b) in (('off_vs_old', (off, old)), ('on_vs_off', (on, off))):
                    v = e_val(a, b)
                    assert v > 1e-12
                    prereg_fail.add((key, arm))
                    assert c['reclassification']['values'][key][arm] == pytest.approx(v, rel=1e-12)
                    first = TC.N2_RECLASSIFICATION['first_record_values'][key][
                        0 if arm == 'off_vs_old' else 1]
                    assert float(f'{v:.3g}') == first, (key, arm, v)
    finally:
        for z in zs.values():
            z.close()
    assert c['pass'] is True and c['failed'] == [] and c['n_gated'] == c['n_gated_passing'] == 138
    assert c1['pass'] is False and len(c1['failed']) == 6
    assert {(f.split(':')[0], f.split(': ')[1]) for f in c1['failed']} == prereg_fail
    assert c['status3']['off']['A']['n_status3_columns'] == 0
    assert c['status3']['on']['A']['n_status3_columns'] == 0


@real
def test_real_x0_is_bitwise():
    x = read_json(_rec('x0') / 'x0.json')
    assert x['reading'] == 'bitwise'
    assert Path(x['old']['dir']).resolve() == (REPROV / 'eig_seed1' / 'export').resolve()
    for name in ('tfm_b_matrices.npz', 'tfm_b_matrices.h5'):
        new, old = Path(x['new']['dir']) / name, Path(x['old']['dir']) / name
        if not (readable_file(new) and readable_file(old)):
            pytest.skip('X0 exports absent or unreadable')
        if name.endswith('.npz'):
            assert sha_file(new) == sha_file(old) == \
                'd6e4da7e2dc6b4cf22cf1cb163a29566853681481d01117a1c44b6b662cf9ddf'


@real
def test_real_n3_rederived_from_the_convention_arrays():
    """N3 of record re-derived from its arrays and replicas: the complex se of
    the five K replicas, |Delta K|/se on both arms, the scalar se (sd ddof
    1 / sqrt 5) and ratios, and the verdict "P3/P5 stand": the on arm's
    largest ratio is 1.82e-2 (R1, production/src, 5012 rad/s) against 0.1;
    the off arm (the clock alone) <= 1.6e-5; old is replica 0 (reprov seed
    1); the record cites the second N2 record (pass) and the P1 checks."""
    cdir = _rec('convention')
    man = read_json(cdir / 'manifest.json')
    assert sha_file(cdir / 'convention_arrays.npz') == man['arrays']['sha256']
    with np.load(cdir / 'convention_arrays.npz') as z:
        arr = {k: z[k] for k in z.files}
    w = arr['omega_rad_s']
    assert w.size == 61 and w[0] == pytest.approx(1e-2) and w[-1] == pytest.approx(1e4)
    worst = {}
    for mesh in ('A', 'R1'):
        kr = arr[f'{mesh}_K_replicas']
        assert kr.shape == (5, 61, 2, 2)
        assert np.array_equal(arr[f'{mesh}_K_old'], kr[0])
        se = np.sqrt((np.abs(kr - kr.mean(axis=0)) ** 2).sum(axis=0) / 20)
        assert np.allclose(arr[f'{mesh}_K_se'], se, rtol=1e-12, atol=0)
        for arm in ('on', 'off'):
            d = arr[f'{mesh}_K_{arm}'] - arr[f'{mesh}_K_old']
            assert np.array_equal(arr[f'{mesh}_delta_K_{arm}'], d)
            r = np.abs(d) / se
            assert np.allclose(arr[f'{mesh}_ratio_{arm}'], r, rtol=1e-12, atol=0)
            worst[(mesh, arm)] = (float(r.max()), np.unravel_index(int(r.argmax()), r.shape))
        for q, row in man['table'][mesh]['scalars'].items():
            vals = np.asarray(row['replicas'])
            se_q = float(np.std(vals, ddof=1) / math.sqrt(5))
            assert row['se'] == pytest.approx(se_q, rel=1e-12)
            assert row['old'] == vals[0]
            for arm in ('on', 'off'):
                rq = abs(row[arm] - row['old']) / se_q
                assert row[f'ratio_{arm}'] == pytest.approx(rq, rel=1e-9, abs=1e-15)
                assert rq <= 0.1, (mesh, q, arm)
    on_max = max(v[0] for k, v in worst.items() if k[1] == 'on')
    assert on_max == pytest.approx(1.82e-2, rel=5e-3) and on_max < 0.1
    (iw, jd, im) = worst[('R1', 'on')][1]
    assert worst[('R1', 'on')][0] == on_max
    assert (jd, im) == (1, 1) and w[iw] == pytest.approx(5011.87, rel=1e-5)
    assert max(v[0] for k, v in worst.items() if k[1] == 'off') <= 1.6e-5
    assert man['verdict'] == 'P3/P5 stand' and man['failed'] == []
    assert man['p1_checks']['on']['pass'] is True and man['p1_checks']['on']['n_refusals'] == 0
    assert man['n2_classification']['sha256'] == sha_file(
        _rec('classification_r2') / 'classification.json')
    assert man['n2_classification']['pass'] is True and man['x0']['reading'] == 'bitwise'
    assert [r['seed'] for r in man['replicas']] == [1, 2, 3, 4, 5]


@real
@pytest.mark.skipif(not FULL, reason='MSRNOISE_P7B4_N3_FULL=1: recompute K from the seven '
                                     'exports (about 3-5 min, <= 3 GB)')
def test_real_n3_k_fields_recomputed_from_the_exports():
    """With MSRNOISE_P7B4_N3_FULL=1: K[omega, detector, mode] of the five
    reprov replicas and the two reruns on A and R1, computed here with
    msrnoise.tfm (pooled, critical, two_moment, own shapes, no fixed-source
    binding), equal the convention arrays; the verdict follows."""
    man = read_json(_rec('convention') / 'manifest.json')
    with np.load(_rec('convention') / 'convention_arrays.npz') as z:
        arr = {k: z[k] for k in z.files}
    dirs = {f'rep{i}': Path(r['dir']) for i, r in enumerate(man['replicas'])}
    dirs.update({k: Path(man['exports'][k]['dir']) for k in ('off', 'on')})
    for mesh in ('A', 'R1'):
        got = {}
        for label, d in dirs.items():
            ds = tfm.open_artifact(d, strict=False)
            op = tfm.build_operator(ds, mesh, grouping='pooled', normalization='critical',
                                    kernel_policy='two_moment', delayed_kernel='element',
                                    shape_moments=None, absorption_kernel='two_moment')
            resp = tfm.solve(op, tfm.REPORTING_OMEGA,
                             [tfm.ProductionScalingMode(label='nu'), tfm.SourceMode(label='src')],
                             [tfm.Detector('births', label='births'),
                              tfm.Detector('production', label='production')])
            got[label] = np.asarray(resp.K, dtype=complex)
            del op, resp, ds
        kr = np.stack([got[f'rep{i}'] for i in range(5)])
        assert np.allclose(kr, arr[f'{mesh}_K_replicas'], rtol=1e-12, atol=0)
        se = np.sqrt((np.abs(kr - kr.mean(axis=0)) ** 2).sum(axis=0) / 20)
        for arm in ('on', 'off'):
            assert np.allclose(got[arm], arr[f'{mesh}_K_{arm}'], rtol=1e-12, atol=0)
            assert float((np.abs(got[arm] - got['rep0']) / se).max()) <= 0.1


def _my_coverage_inputs(rec):
    """The coverage model's inputs read here: R1 M0 of each source export
    (seed order), the union bank's R1 columns and the pilot kernel's M0."""
    import h5py
    m0, cols, n = {}, None, None
    for se in rec['source_exports']:
        d = Path(se['dir'])
        man = read_json(d / 'manifest.json')
        with np.load(d / 'tfm_b_matrices.npz') as z:
            m0[se['seed']] = np.asarray(z['r1_nu_fission_mom_mean'][0], dtype=float)
        mesh = man['meshes']['R1']
        with h5py.File(man['statepoint'], 'r') as f:
            b = f['source_bank'][()]
        r = np.stack([b['r']['x'], b['r']['y'], b['r']['z']], axis=1)
        dims = np.asarray(mesh['dims'])
        ll, ur = np.asarray(mesh['lower_left'], float), np.asarray(mesh['upper_right'], float)
        ijk = np.floor((r - ll) / (ur - ll) * dims).astype(int)
        inside = np.all((ijk >= 0) & (ijk < dims), axis=1)
        flat = (ijk[:, 0] + dims[0] * (ijk[:, 1] + dims[1] * ijk[:, 2]))[inside]
        cols = np.zeros(int(np.prod(dims)), bool) if cols is None else cols
        cols[flat] = True
        n = int(man['budget']['n_particles'] * man['budget']['n_realizations'])
    return m0, cols, n


@real
def test_real_ce_fs_coverage_reproduces_p7r1(tmp_path):
    """702cac3 ce_fs_coverage on p7-r1's inputs (the five reprov exports and
    the R1 pilot) reproduces coverage_R1/coverage.json, and its model is
    re-derived here: the proxy share per k (the replica production in
    elements the union of k others leaves empty), alpha the LAST local slope,
    the floor (production in columns without a union-bank site), the
    per-seed N = N_p ((s - floor)/(0.8e-3 - floor))^(1/alpha), batches at
    200000 particles; a pilot whose share is not above the floor is refused
    (REV-ce633cc-03)."""
    _need('P7_R1')
    rec = read_json(P7_R1 / 'coverage_R1' / 'coverage.json')
    pilot = Path(rec['pilot']['dir'])
    if not all(readable_dir(se['dir']) for se in rec['source_exports']) or \
            not readable_dir(pilot):
        pytest.skip('real TFM exports / runs not present or unreadable (00runs)')
    pytest.importorskip('h5py')
    got = read_json(TC.ce_fs_coverage([se['dir'] for se in rec['source_exports']],
                                      tmp_path / 'cov', 'R1', pilot=pilot,
                                      particles=rec['projection']['particles']))
    for k in ('eigenvalue_proxy', 'union_bank', 'floor_columns_without_sites', 'projection'):
        assert got[k] == rec[k], k
    import itertools
    m0, cols, n1 = _my_coverage_inputs(rec)
    seeds = sorted(m0)
    means = []
    for k in range(1, len(seeds)):
        vals = []
        for s_ in seeds:
            for comb in itertools.combinations([o for o in seeds if o != s_], k):
                cov = np.any([m0[o] > 0 for o in comb], axis=0)
                vals.append(m0[s_][(m0[s_] > 0) & ~cov].sum() / m0[s_].sum())
        means.append(np.mean(vals))
    slopes = [math.log(means[i] / means[i + 1]) / math.log((i + 2) / (i + 1))
              for i in range(len(means) - 1)]
    alpha = slopes[-1]
    assert rec['eigenvalue_proxy']['alpha'] == pytest.approx(alpha, rel=1e-12)
    assert rec['eigenvalue_proxy']['local_slopes'] == pytest.approx(slopes, rel=1e-12)
    assert rec['union_bank']['columns_with_sites'] == int(cols.sum())
    with np.load(pilot / 'tfm_c_ce_fixed_source_kernel.npz') as z:
        mfs = np.asarray(z['M_mean'][0], dtype=float)
    n_p = read_json(pilot / 'manifest.json')['histories']
    need = {}
    for s_ in seeds:
        fl = m0[s_][:, ~cols].sum() / m0[s_].sum()
        sh = m0[s_][(m0[s_] > 0) & ~(mfs > 0)].sum() / m0[s_].sum()
        assert rec['floor_columns_without_sites'][str(s_)] == pytest.approx(fl, rel=1e-12)
        need[s_] = n_p * ((sh - fl) / (0.8e-3 - fl)) ** (1 / alpha)
        assert rec['projection']['histories_required_per_seed'][str(s_)] == \
            pytest.approx(need[s_], rel=1e-10)
    assert rec['projection']['batches'] == math.ceil(max(need.values()) / 200000) == 218
    # a pilot whose share is not above the floor (every element tallied) is refused
    full = tmp_path / 'pilot_full'
    full.mkdir()
    write_json(full / 'manifest.json', dict(read_json(pilot / 'manifest.json')))
    np.savez(full / 'tfm_c_ce_fixed_source_kernel.npz', M_mean=np.ones((3,) + mfs.shape))
    with pytest.raises(ValueError, match='not above its floor'):
        TC.ce_fs_coverage([se['dir'] for se in rec['source_exports']], tmp_path / 'cov2', 'R1',
                          pilot=full, particles=200000)


@real
def test_real_claim_band_with_delta():
    """The convention record's claim band with the Delta (reported, not
    gated): the tool's _claim_band_with_delta on the P5 R1 case of record and
    the convention arrays reproduces the record, and the spreads are
    re-derived here: q = K_A / (K_R1 + Delta_R1) (and K_A + Delta_A on both
    sides) on the replica means of births/production x nu/src, gain spread
    | |q| - 1 |, phase spread |arg q| (REV-ce633cc-03)."""
    cdir = _rec('convention')
    man = read_json(cdir / 'manifest.json')
    cb = man['claim_band_with_delta']
    case = Path(cb['case'])
    if not readable_file(case / 'tfm_kernel.npz'):
        pytest.skip('real TFM exports / runs not present or unreadable (00runs)')
    assert sha_file(case / 'manifest.json') == cb['case_manifest_sha256']
    with np.load(cdir / 'convention_arrays.npz') as z:
        arr = {k: z[k] for k in z.files}
    assert TC._claim_band_with_delta(case, None, arr) == json.loads(json.dumps(cb))
    cfg = read_json(case / 'resolved_config.json')
    dets = [d['id'] for d in cfg['detectors']]
    modes = [m['id'] for m in cfg['modes']]
    with np.load(case / 'tfm_kernel.npz') as z:
        kx, K = z['cross_mesh_K'], z['K']
    ka = kx.mean(axis=0)
    kb = K[:, :, [dets.index('births'), dets.index('production')]][
        :, :, :, [modes.index('nu'), modes.index('src')]].mean(axis=0)
    for label, a, b in (('as_recorded', ka, kb),
                        ('delta_on_R1_side', ka, kb + arr['R1_delta_K_on']),
                        ('delta_on_both_sides', ka + arr['A_delta_K_on'],
                         kb + arr['R1_delta_K_on'])):
        q = a / b
        assert cb[label]['gain_spread_max'] == pytest.approx(
            float(np.abs(np.abs(q) - 1).max()), rel=1e-12), label
        assert cb[label]['phase_spread_max_rad'] == pytest.approx(
            float(np.abs(np.angle(q)).max()), rel=1e-12), label
        claimed = ((np.abs(np.abs(q) - 1) < 0.02) & (np.abs(np.angle(q)) < 0.02)).reshape(
            61, -1).all(axis=1)
        assert cb[label]['n_claimed'] == int(claimed.sum()) == 36, label


def test_without_00runs_every_real_data_test_skips(monkeypatch, tmp_path):
    """With the real-data roots None, as in CI, every real-data test skips
    (pytest.skip) before building a path; every test_real_* of the module is
    called here (a new one must be added)."""
    for name in ('REAL', 'P7B4_R1', 'REAL_BUILD_RECORD', 'REPROV', 'P7_R1'):
        monkeypatch.setitem(globals(), name, None)
    calls = {n: (lambda f=globals()[n]: f(tmp_path) if 'tmp_path' in f.__code__.co_varnames[
        :f.__code__.co_argcount] else f()) for n in globals() if n.startswith('test_real_')}
    assert len(calls) == 11
    for name, fn in calls.items():
        with pytest.raises(pytest.skip.Exception, match='not present'):
            fn()


# ============================================================== D1: fixed-source generate (openmc)

@pytest.fixture
def gen_world(tmp_path, monkeypatch):
    """A deck and two TFM-B P3 synthetic source exports whose pinned
    statepoints hold 40-site final banks (h5py), and a pinned synthetic build
    record; needs the .venv openmc (source file and tallies writers)."""
    pytest.importorskip('h5py')
    pytest.importorskip('openmc')
    deck = tmp_path / 'deck'
    deck.mkdir()
    (deck / 'geometry.xml').write_text('<geometry><cell id="1" material="1"/></geometry>\n')
    (deck / 'materials.xml').write_text('<materials><material id="1"/></materials>\n')
    (deck / 'settings.xml').write_text(SRC)
    banks, exps = [], []
    for s in (1, 2):
        e = P1.make(tmp_path, 'p3', seed=s, name=f'gsrc{s}')
        b = bank(40, seed=100 + s)
        b['time'] = np.linspace(1.0, 2.0, 40)            # banked times: reset to 0 by generate
        b['wgt'] = 0.5 + 0.01 * np.arange(40)
        sp = write_sp(tmp_path / f'gsrc{s}' / 'statepoint.150.h5', source_bank=b)

        def ed(m, sp=sp):
            m.update(statepoint=str(sp), statepoint_sha256=sha_file(sp), deck_dir=str(deck),
                     deck_sha256=P.deck_sha256(deck), deck_sha256_definition='synthetic')
            m['run_inputs_sha256'].update({n: sha_file(deck / n)
                                           for n in ('geometry.xml', 'materials.xml')})
            for i, k in enumerate(('A', 'R1')):
                m['meshes'][k]['id'] = 1 + i
        e.edit(ed)
        banks.append(b)
        exps.append(e)
    br, brsha = build_record(tmp_path)
    monkeypatch.setattr(TC, 'BUILD_RECORD_SHA256', brsha)
    return {'deck': deck, 'exps': exps, 'banks': banks, 'br': br, 'brsha': brsha,
            'tmp': tmp_path}


@pytest.mark.parametrize('flag', ['on', 'off'])
def test_ce_fs_generate_writes_a_version_2_run_directory(gen_world, flag):
    """702cac3 + P7b4 D1: source.h5 is the union of the exports' final banks
    in seed order, every field kept but time (0); settings.xml is the deck's
    with the recorded changes and, last, the one opt-in line; the spec is a
    version-2 spec naming the build of record from the build record; the
    time edges are P2's (0, then 10 and 40 log points per decade); the
    tallies carry the TFM-B ids."""
    import h5py
    w = gen_world
    out = w['tmp'] / f'gen_{flag}'
    spec = read_json(TC.ce_fs_generate([e.root for e in reversed(w['exps'])], out,
                                       meshes=('R1', 'A'), particles=100, batches=5, seed=9,
                                       label='t', birth_inheritance=flag, build_record=w['br']))
    with h5py.File(out / 'source.h5', 'r') as f:
        got = f['source_bank'][()]
    union = np.concatenate(w['banks'])
    assert len(got) == 80
    for fld in union.dtype.names:
        if fld == 'time':
            assert np.all(got['time'] == 0.0)
        else:
            assert np.array_equal(got[fld], union[fld]), fld
    root = ET.parse(out / 'settings.xml').getroot()
    value = {'on': 'true', 'off': 'false'}[flag]
    assert root[-1].tag == OPT_TAG and root[-1].text == value and not root[-1].attrib
    assert [n.tag for n in root].count(OPT_TAG) == 1
    assert (root.findtext('run_mode'), root.findtext('particles'), root.findtext('batches'),
            root.findtext('seed'), root.findtext('create_fission_neutrons')) == (
        'fixed source', '100', '5', '9', 'false')
    assert root.find('inactive') is None and root.find('output').findtext('tallies') == 'false'
    assert root.find('resonance_scattering').findtext('enable') == 'true'
    src = root.find('source')
    assert src.get('file', src.findtext('file')) == 'source.h5'
    final = (out / 'settings.xml').read_bytes()
    base = final.decode().replace(opt_line(value) + '\n', '').encode()
    assert TC.one_element_check(base, final, value)['pass']
    assert spec['settings_opt_in']['src_sha256'] == sha_bytes(base)
    assert spec['settings_opt_in']['final_sha256'] == sha_bytes(final)
    assert spec['settings_changes'][OPT_TAG] == value
    assert spec['artifact_schema_version'] == 2
    assert spec['secondary_birth_inheritance'] is (flag == 'on')
    eb = spec['expected_build']
    assert {k: eb[k] for k in TC.BUILD_KEYS} == {
        'executable_sha256': BL_EXE, 'libopenmc_sha256': BL_LIB, 'commit_hash_printed': BL_COMMIT}
    assert eb['build_record'] == {'path': str(w['br'].resolve()), 'sha256': w['brsha']}
    assert spec['source_exports_build'] == {'libopenmc_sha256': P1.BUILD_1[0],
                                            'commit_hash_printed': P1.BUILD_1[1]}
    assert [r['seed'] for r in spec['source_exports']] == [1, 2]
    edges = {'A': np.concatenate([[0.0], np.logspace(-8, -1, 71)]),
             'B': np.concatenate([[0.0], np.logspace(-9, -1, 321)])}
    for k in ('A', 'B'):
        assert np.allclose(spec['time_edges'][k], edges[k], rtol=1e-14, atol=0)
    ids = {int(t.get('id')): t for t in ET.parse(out / 'tallies.xml').getroot().iter('tally')}
    assert set(ids) == {31, 32, 41, 42, 33, 34, 35, 36}
    assert {n: t['id'] for n, t in spec['tallies'].items()} == {
        'A_fs_time_elem': 31, 'A_fs_mom_elem': 32, 'R1_fs_time_elem': 41, 'R1_fs_mom_elem': 42,
        'fs_time_glob': 33, 'fs_mom_glob': 34, 'fs_time_mom': 35, 'fs_nxn': 36}
    assert spec['tallies']['fs_nxn']['scores'] == ['(n,2n)', '(n,3n)', '(n,4n)']
    assert spec['inputs_sha256'] == {n: sha_file(out / n) for n in (*P.RUN_INPUTS, 'source.h5')}
    assert spec['source_file']['n_sites'] == 80 and spec['source_file']['time'] == 'all 0.0'


def test_ce_fs_generate_refusals(gen_world):
    """A deck <seed>, a deck input that is not the exports' run input, and a
    build record other than the pinned one refuse the generation; nothing is
    written as a spec."""
    w = gen_world
    es = [e.root for e in w['exps']]
    kw = dict(particles=100, batches=5, seed=9, birth_inheritance='on')
    with pytest.raises(ValueError, match='is not the build of record'):
        p, _ = build_record(w['tmp'], name='other', lib='3' * 64)
        TC.ce_fs_generate(es, w['tmp'] / 'g1', build_record=p, **kw)
    (w['deck'] / 'settings.xml').write_text(SRC.replace('  <inactive>50</inactive>\n',
                                                        '  <inactive>50</inactive>\n'
                                                        '  <seed>3</seed>\n'))
    for e in w['exps']:
        e.edit(lambda m: m.update(deck_sha256=P.deck_sha256(w['deck'])))
    with pytest.raises(ValueError, match='already set <seed>'):
        TC.ce_fs_generate(es, w['tmp'] / 'g2', build_record=w['br'], **kw)
    (w['deck'] / 'settings.xml').write_text(SRC)
    (w['deck'] / 'materials.xml').write_text('<materials><material id="2"/></materials>\n')
    for e in w['exps']:
        e.edit(lambda m: m.update(deck_sha256=P.deck_sha256(w['deck'])))
    with pytest.raises(ValueError, match="deck materials.xml differs from the source runs"):
        TC.ce_fs_generate(es, w['tmp'] / 'g3', build_record=w['br'], **kw)
    for g in ('g1', 'g2', 'g3'):
        assert not (w['tmp'] / g / TC.CE_SPEC).exists()


# ============================================== D3: N0, the neutrality manifest, D5 build-link

DGB_BINS = (7, 256, 256)


def ifp_sp(path, *, b, k=1.0123, ifp=(5.1e-5, 7.0e-3, 1.0), born=None, n=100):
    """A statepoint as N0/N1 read it: source_bank, k_combined (mean, std),
    the unfiltered IFP tally 1 (time, beta numerator, denominator; results
    hold the sums over n realizations) and, for the born inputs, tally 2
    [DelayedGroupBorn(0..6), MeshBorn, Mesh] x nu-fission (track length)."""
    h5py = pytest.importorskip('h5py')
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as f:
        f.create_dataset('source_bank', data=b)
        f.create_dataset('k_combined', data=np.array([k, 4.0e-4]))
        t = f.create_group('tallies')
        g = t.create_group('tally 1')
        g['n_filters'] = 0
        g['score_bins'] = np.array([b'ifp-time-numerator', b'ifp-beta-numerator',
                                    b'ifp-denominator'])
        g['n_realizations'] = n
        res = np.zeros((1, 3, 2))
        res[0, :, 0] = np.asarray(ifp) * n
        g['results'] = res
        if born is not None:
            fl = t.create_group('filters')
            for i, (typ, nb) in zip((7, 1, 2), (('delayedgroupborn', 7), ('meshborn', 256),
                                                 ('mesh', 256))):
                h = fl.create_group(f'filter {i}')
                h['type'] = typ.encode()
                h['n_bins'] = nb
            g2 = t.create_group('tally 2')
            g2['n_filters'] = 3
            g2['filters'] = np.array([7, 1, 2])
            g2['score_bins'] = np.array([b'nu-fission'])
            g2['estimator'] = b'tracklength'
            g2['n_realizations'] = n
            r2 = np.zeros((born.size, 1, 2))
            r2[:, 0, 0] = born.ravel() * n
            g2['results'] = r2
    return Path(path)


def born_tally(seed=3):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.5, 1.5, DGB_BINS)
    return a * (10.0 ** -np.arange(7))[:, None, None]


def born_on_tally():
    """The born-on run's tally 2: born_tally() with 1 % of every MeshBorn bin
    3 moved to bin 4 at fixed (DGB, Mesh) bin (the MeshBorn sums kept)."""
    t = born_tally()
    s = 0.01 * t[:, 3, :]
    t[:, 3, :] -= s
    t[:, 4, :] += s
    return t


@pytest.fixture
def d3_world(neutral, monkeypatch):
    """The D3 references (clean base, born inputs) and run templates: every
    new-build run reproduces its reference's bank, k and IFP denominator and
    beta numerator, with the clock adding 1.4e-8 to the time numerator; the
    born-on run re-attributes the born tally between MeshBorn bins."""
    pytest.importorskip('h5py')
    n = neutral
    b = bank(seed=21)
    t = n['tmp'] / 'templates'
    refs = {'clean': ifp_sp(t / 'clean_ref.h5', b=b), 'born': ifp_sp(t / 'born_ref.h5', b=b,
                                                                     born=born_tally())}
    monkeypatch.setattr(TC, 'CLEAN_BASE_SP_SHA256', sha_file(refs['clean']))
    monkeypatch.setattr(TC, 'BORN_SP_SHA256', sha_file(refs['born']))
    clk = (5.1e-5 * (1 + 1.4e-8), 7.0e-3, 1.0)
    on_born = born_on_tally()
    tpl = {'n0': refs['clean'], 'clean_off': ifp_sp(t / 'clean_off.h5', b=b, ifp=clk),
           'clean_on': ifp_sp(t / 'clean_on.h5', b=b, ifp=clk),
           'born_off': ifp_sp(t / 'born_off.h5', b=b, ifp=clk, born=born_tally()),
           'born_on': ifp_sp(t / 'born_on.h5', b=b, ifp=clk, born=on_born)}
    monkeypatch.setattr(TC, 'P3_BUILD', dict(n['fb'].values))
    return dict(n, refs=refs, tpl=tpl, bank=b)


def d3_run(w, monkeypatch, name, inputs, flag, template):
    run = w['tmp'] / 'd3' / name
    TC.neutrality_generate(w['src'], inputs, run, flag, None if flag == 'none' else w['br'])
    monkeypatch.setenv('FAKE_OPENMC_TEMPLATE', str(template))
    TC.neutrality_run(run, str(w['fb'].exe))
    monkeypatch.delenv('FAKE_OPENMC_TEMPLATE')
    return run


def d3_manifest(w, monkeypatch, tpl=None, out='d3man'):
    tpl = dict(w['tpl'], **(tpl or {}))
    n0run = d3_run(w, monkeypatch, f'{out}_n0', 'clean_base', 'none', tpl['n0'])
    n0 = read_json(TC.neutrality_n0(n0run, w['refs']['clean'], w['tmp'] / f'{out}_n0rec'))
    runs = {k: d3_run(w, monkeypatch, f'{out}_{k}', 'clean_base' if k.startswith('clean')
                      else 'born', k.split('_')[1], tpl[k])
            for k in ('clean_off', 'clean_on', 'born_off', 'born_on')}
    path = TC.neutrality_manifest(w['tmp'] / f'{out}_n0rec', runs, w['refs']['clean'],
                                  w['refs']['born'], w['tmp'] / out)
    return n0, read_json(path), path


def test_n0_and_the_d3_manifest_pass_and_link(d3_world, monkeypatch):
    """N0 (the P3 build on the clean-base inputs) passes on a reproduced bank,
    k and three IFP scores; the D3 manifest passes N1 (banks bitwise, k, beta
    and IFP E, Lambda +1.4e-8, the born tally rows) and carries what
    _neutrality_reference reads; the build-link tool writes a record only
    after load_build_link verified it."""
    w = d3_world
    n0, man, path = d3_manifest(w, monkeypatch)
    assert n0['pass'] is True and n0['checks']['R-BANK']['pass'] is True
    assert man['pass'] is True and man['n1_pass'] is True and man['stops'] == []
    for run in ('clean_off', 'clean_on', 'born_off', 'born_on'):
        lam = man['checks'][run]['Lambda']
        assert lam['pass'] is True and lam['value'] == pytest.approx(1.4e-8, rel=1e-6)
    share = man['checks']['born tally 2']['on vs off: re-attribution (recorded)']['share']
    assert share == pytest.approx(0.01 * born_tally()[:, 3, :].sum() / born_tally().sum(),
                                  rel=1e-9)
    b = man['binary']
    assert (b['executable_sha256'], b['libopenmc_sha256'], b['build_record_sha256']) == (
        w['fb'].values['executable_sha256'], w['fb'].values['libopenmc_sha256'], w['brsha'])
    rec = validate.CheckRecord({})
    ref, vals = validate._neutrality_reference(
        rec, {'manifest': {'path': str(path), 'sha256': sha_file(path)}},
        [(w['fb'].values['libopenmc_sha256'], BL_COMMIT)], path.parent)
    assert ref == sha_file(w['refs']['clean']) and vals['commit_printed'] == BL_COMMIT
    # D5: the build-link tool over this manifest
    monkeypatch.setattr(validate, 'BUILD_LINK_BUILD_RECORD_SHA256', w['brsha'])
    monkeypatch.setattr(validate, 'BUILD_LINK_CLEAN_BASE_SHA256', ref)
    conv = w['tmp'] / 'conv' / 'manifest.json'
    write_json(conv, {'kind': 'tfm_c convention measurement', 'verdict': 'P3/P5 stand'})
    k = make_v2(w['tmp'], name='k_link', build=(w['fb'].values['libopenmc_sha256'], BL_COMMIT),
                exe=w['fb'].values['executable_sha256'],
                br={'path': str(w['br'].resolve()), 'sha256': w['brsha']})
    out = TC.build_link(w['br'], path.parent, conv.parent, 'on', [k.root], w['tmp'] / 'link')
    g = tfm.load_gate_record(out, sha_file(out))
    assert g.record.refusals == [] and g.record.warnings == []
    assert g.neutrality_reference == ref and set(g.pinned_artifacts) == {k.manifest_sha}
    lk = read_json(out)
    assert (lk['kind'], lk['phase'], lk['secondary_birth_inheritance']) == (
        'tfm_c build link', 'TFM-C P7b', True)
    # a record the loader refuses is not written (the opt-in differs from the kernel's)
    with pytest.raises(TFMDataError):
        TC.build_link(w['br'], path.parent, conv.parent, 'off', [k.root], w['tmp'] / 'link_off')
    assert not (w['tmp'] / 'link_off' / 'manifest.json').exists()
    write_json(conv, {'kind': 'tfm_c convention measurement', 'verdict': 'rerun'})
    with pytest.raises(ValueError, match="verdict 'P3/P5 stand'"):
        TC.build_link(w['br'], path.parent, conv.parent, 'on', [k.root], w['tmp'] / 'link_rr')


def test_n0_fails_on_the_time_numerator_or_the_bank(d3_world, monkeypatch):
    """N0 runs the P3 build, whose clock resets: the IFP time numerator must
    match too; one bank byte fails R-BANK."""
    w = d3_world
    t = w['tmp'] / 'templates'
    for i, tpl in enumerate((ifp_sp(t / 'n0_time.h5', b=w['bank'], ifp=(5.1e-5 * (1 + 1e-9),
                                                                          7.0e-3, 1.0)),
                             ifp_sp(t / 'n0_bank.h5', b=np.where(np.arange(10000) == 5,
                                                                 bank(seed=22), w['bank'])))):
        run = d3_run(w, monkeypatch, f'n0bad{i}', 'clean_base', 'none', tpl)
        n0 = read_json(TC.neutrality_n0(run, w['refs']['clean'], w['tmp'] / f'n0bad{i}rec'))
        assert n0['pass'] is False


CLK = (5.1e-5 * (1 + 1.4e-8), 7.0e-3, 1.0)
D3_FAILS = {
    'lambda_decrease': {('clean_off', 'Lambda'), ('clean_on', 'Lambda')},
    'born_type_shift': {('born tally 2', 'on vs reference: summed over MeshBorn, per (DGB bin, '
                                         'Mesh bin)'),
                        ('born tally 2', 'on vs off: summed over MeshBorn')},
    # (k x (1 + 1e-9) with the clock's +1.4e-8 on the time numerator: Lambda stays >= 0)
    'k_off': {('clean_off', 'k_combined'), ('clean: on vs off', 'k_combined')},
    'bank': {('born_off', 'R-BANK vs clean base'), ('born_off', 'R-BANK vs born reference'),
             ('born: on vs off', 'R-BANK on vs off')},
    # the leak test (addendum N1: "on vs off ... every IFP score E"): the on arm's time
    # numerator x (1 + 1e-9), its Lambda still inside [-1e-12, 1e-4] (REV-ce633cc-01)
    'clean_on_time_numerator': {('clean: on vs off', 'ifp-time-numerator')},
    'born_on_time_numerator': {('born: on vs off', 'ifp-time-numerator')}}


@pytest.mark.parametrize('case', sorted(D3_FAILS))
def test_d3_manifest_fails_an_n1_criterion(d3_world, monkeypatch, case):
    """One N1 criterion broken at a time, everything else as in the passing
    world: a Lambda decrease of 1e-6 (clean off and on alike), a born-type
    shift of the born tally that keeps the sum over born type and MeshBorn,
    k off by 1e-9, one bank site, and the leak test: the on arm's time
    numerator x (1 + 1e-9) with its Lambda in bounds (clean, born); exactly
    the expected criteria fail."""
    w = d3_world
    t = w['tmp'] / 'templates'
    if case == 'lambda_decrease':
        low = (5.1e-5 * (1 - 1e-6), 7.0e-3, 1.0)
        tpl = {'clean_off': ifp_sp(t / 'x_off.h5', b=w['bank'], ifp=low),
               'clean_on': ifp_sp(t / 'x_on.h5', b=w['bank'], ifp=low)}
    elif case == 'born_type_shift':
        bt = born_tally()
        s = 0.01 * bt[1]
        bt[1] -= s
        bt[2] += s
        tpl = {'born_on': ifp_sp(t / 'x.h5', b=w['bank'], ifp=CLK, born=bt)}
    elif case == 'k_off':
        tpl = {'clean_off': ifp_sp(t / 'x.h5', b=w['bank'], k=1.0123 * (1 + 1e-9), ifp=CLK)}
    elif case.endswith('_on_time_numerator'):
        leak = (CLK[0] * (1 + 1e-9), CLK[1], CLK[2])
        tpl = ({'clean_on': ifp_sp(t / 'x.h5', b=w['bank'], ifp=leak)} if case.startswith('clean')
               else {'born_on': ifp_sp(t / 'x.h5', b=w['bank'], ifp=leak, born=born_on_tally())})
    else:
        tpl = {'born_off': ifp_sp(t / 'x.h5', b=np.where(np.arange(10000) == 9, bank(seed=23),
                                                         w['bank']), ifp=CLK,
                                  born=born_tally())}
    _, man, _ = d3_manifest(w, monkeypatch, tpl=tpl, out=f'd3_{case}')
    assert man['pass'] is False and man['n1_pass'] is False
    assert {(g['run'], g['criterion']) for g in man['gated'] if not g['pass']} == D3_FAILS[case]
    if case.endswith('_on_time_numerator'):
        run = case.split('_')[0] + '_on'
        lam = man['checks'][run]['Lambda']
        assert lam['pass'] is True and -1e-12 <= lam['value'] <= 1e-4
        assert lam['value'] == pytest.approx((1 + 1.4e-8) * (1 + 1e-9) - 1, rel=1e-6)


def test_eigen_rerun_export_writes_the_wrapper_record(rerun_world, monkeypatch):
    """D2 steps 6-8: the copied-back run directory must equal its run
    record's sha256 list; the unchanged tools/tfm_b_p3.py export (stubbed
    here past tools/tfm_b.py _load_run_record, which it calls first) must read
    the run's statepoint; the wrapper record holds the generated and final
    inputs, the one-line settings diff, the two spec paths, the build checks,
    the attribute, the statepoint and export sha256, host and threads."""
    pytest.importorskip('h5py')
    n = rerun_world
    import tfm_b_p3 as B3

    def export(run_dir, out_dir, statepoint=None, write_h5=True):
        info, spec, sp, sp_sha = B._load_run_record(Path(run_dir), statepoint)
        out = Path(out_dir)
        out.mkdir(parents=True)
        (out / B.NPZ).write_bytes(b'npz')
        write_json(out / B.MANIFEST, {'statepoint_sha256': sp_sha,
                                      'artifacts_sha256': {B.NPZ: sha_file(out / B.NPZ)}})
        return out / B.MANIFEST
    monkeypatch.setattr(B3, 'export', export)
    ref = reference_run(n['tmp'])
    run = n['tmp'] / 'rr_export'
    gen = read_json(TC.eigen_rerun_generate(DECK, 1, ref, 'on', n['br'], run))
    rr = read_json(TC.eigen_rerun_run(run, str(n['fb'].exe)))
    rec = read_json(TC.eigen_rerun_export(run, n['tmp'] / 'rr_x', n['tmp'] / 'rr_record.json'))
    assert rec['generated_inputs_sha256'] == REPROV_SEED1_INPUTS
    assert rec['final_inputs_sha256'] == {k: sha_file(run / k) for k in P.RUN_INPUTS}
    assert rec['spec_json_diff_paths'] == [['inputs_sha256', 'settings.xml'], ['settings_opt_in']]
    plus = [ln for ln in rec['settings_diff_lines'] if ln.startswith('+') and not
            ln.startswith('+++')]
    minus = [ln for ln in rec['settings_diff_lines'] if ln.startswith('-') and not
             ln.startswith('---')]
    assert plus == ['+' + opt_line('true')] and minus == []
    assert rec['build_check']['pre_run']['equal'] is True
    assert rec['build_check']['post_run']['equal'] is True
    assert rec['opt_in_attribute']['on'] is True and rec['attribute_matches_flag'] is True
    assert rec['statepoint_sha256'] == rr['statepoint_sha256'] == sha_file(run / rr['statepoint'])
    assert rec['export']['manifest_sha256'] == sha_file(n['tmp'] / 'rr_x' / B.MANIFEST)
    assert rec['OMP_NUM_THREADS'] == '12' and rec['host'] == rr['host']
    assert rec['build_record'] == gen['expected_build']['build_record']
    with pytest.raises(ValueError, match='append-only'):
        TC.eigen_rerun_export(run, n['tmp'] / 'rr_x2', n['tmp'] / 'rr_record.json')
    (run / 'run_stdout.log').write_text('edited after the run')
    with pytest.raises(ValueError, match='files differ from the run record'):
        TC.eigen_rerun_export(run, n['tmp'] / 'rr_x3', n['tmp'] / 'rr_record3.json')
    assert not (n['tmp'] / 'rr_record3.json').exists()


def _stub_b3_generate(monkeypatch, src_dir):
    """tools/tfm_b_p3.py generate replaced by a copy of four synthetic inputs
    and a spec as it writes one (inputs_sha256 last), so that the D2 wrapper
    runs without openmc (CI); the wrapper, not generate, is under test."""
    import tfm_b_p3 as B3

    def generate(deck_dir, out_dir, seed, budget=None, born_meshes=None):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for n in P.RUN_INPUTS:
            shutil.copyfile(Path(src_dir) / n, out / n)
        spec = {'kind': 'eigenvalue', 'phase': 'TFM-B P3', 'seed': int(seed),
                'settings_additions': {'seed': int(seed)}, 'meshes': {'A': {'id': 1}},
                'tally_memory': {'bytes': 1024, 'p3_bytes': 512},
                'inputs_sha256': {n: sha_file(out / n) for n in P.RUN_INPUTS},
                'generated': '2026-10-09T00:00:00Z', 'tool': {'path': 'tools/tfm_b_p3.py'}}
        (out / B.SPEC).write_text(B._dumps(spec))
        return out / B.SPEC
    monkeypatch.setattr(B3, 'generate', generate)


def test_eigen_rerun_wrapper_without_openmc(neutral, monkeypatch):
    """The D2 wrapper with tools/tfm_b_p3.py generate stubbed (CI): the
    regenerated inputs must be the reference run's (MD38); settings.xml
    gains the one line; the spec's JSON diff is exactly
    inputs_sha256.settings.xml and settings_opt_in (MD39); the rewritten run
    directory passes tools/tfm_b.py _load_run_record (MD7)."""
    n = neutral
    _stub_b3_generate(monkeypatch, n['src'])
    ref = reference_run(n['tmp'], n['shas'], name='ref_stub')
    out = n['tmp'] / 'stub_rerun'
    TC.eigen_rerun_generate(n['tmp'], 1, ref, 'off', n['br'], out)
    spec0, spec1 = read_json(out / 'tfm_b_spec.generate.json'), read_json(out / B.SPEC)
    assert leaf_paths(spec0, spec1) == [['inputs_sha256', 'settings.xml'], ['settings_opt_in']]
    assert (out / 'settings.xml').read_bytes() == with_line(SRC, opt_line('false')).encode()
    assert spec1['inputs_sha256'] == {k: sha_file(out / k) for k in P.RUN_INPUTS}
    sp = out / 'statepoint.150.h5'
    sp.write_bytes(b'a statepoint')
    write_json(out / B.RUN_INFO, {'tool': 'tfm_b run', 'returncode': 0,
                                  'inputs_sha256': {k: sha_file(out / k) for k in P.RUN_INPUTS},
                                  'statepoints_sha256': {sp.name: sha_file(sp)}})
    assert B._load_run_record(out)[1] == spec1
    bad = reference_run(n['tmp'], dict(n['shas'], **{'geometry.xml': '0' * 64}), name='ref_bad')
    with pytest.raises(ValueError, match='differ from the reference run'):
        TC.eigen_rerun_generate(n['tmp'], 1, bad, 'on', n['br'], n['tmp'] / 'stub_bad')
    assert not (n['tmp'] / 'stub_bad' / TC.RERUN_GEN).exists()


def test_eigen_rerun_export_refuses_an_export_of_another_statepoint(neutral, monkeypatch):
    """D2 step 7: the export manifest must pin the run's statepoint (sha256);
    an export that read another one is refused and no wrapper record is
    written (V43). tfm_b_p3.py generate and export are stubbed (no openmc)."""
    pytest.importorskip('h5py')
    n = neutral
    import tfm_b_p3 as B3
    _stub_b3_generate(monkeypatch, n['src'])
    ref = reference_run(n['tmp'], n['shas'], name='ref_v43')
    run = n['tmp'] / 'v43'
    TC.eigen_rerun_generate(n['tmp'], 1, ref, 'on', n['br'], run)
    TC.eigen_rerun_run(run, str(n['fb'].exe))
    seen = []

    def export(run_dir, out_dir, statepoint=None, write_h5=True):
        B._load_run_record(Path(run_dir), statepoint)
        out = Path(out_dir)
        out.mkdir(parents=True)
        (out / B.NPZ).write_bytes(b'npz')
        sha = '0' * 64 if seen else sha_file(Path(run_dir) / 'statepoint.150.h5')
        seen.append(sha)
        write_json(out / B.MANIFEST, {'statepoint_sha256': sha,
                                      'artifacts_sha256': {B.NPZ: sha_file(out / B.NPZ)}})
        return out / B.MANIFEST
    monkeypatch.setattr(B3, 'export', export)
    rec = read_json(TC.eigen_rerun_export(run, n['tmp'] / 'v43_x1', n['tmp'] / 'v43_rec1.json'))
    assert rec['statepoint_sha256'] == seen[0]
    with pytest.raises(ValueError, match='the export read another statepoint'):
        TC.eigen_rerun_export(run, n['tmp'] / 'v43_x2', n['tmp'] / 'v43_rec2.json')
    assert not (n['tmp'] / 'v43_rec2.json').exists()
