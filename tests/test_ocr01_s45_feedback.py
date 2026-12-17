"""TASK-20261124-03 P2: the MSRE feedback comparison and its digitizer
(OCR-20261123-01 S4 findings).

References are built here from the card, never from the scripts' outputs:

* F1 (REV-524c9f0-01, ``scripts/msre_digitize.py survey``): render
  directories and manifests written here as ``render`` writes them (schema,
  poppler version, dpi, printed page, PNG sha256 and size, command), the
  figure's ``render`` block built from the same facts. A directory without
  a manifest, a manifest whose record differs from the figure's in any field,
  a page the manifest lacks, and a PNG changed after the manifest exit 2
  before anything is written; a matching render surveys every panel on its
  own page and records each surveyed page's PNG sha256 (hashlib here), and a
  real survey equals the library result. With the gitignored records, the
  survey of the four committed E2 files against the render record equals
  ``survey-r5`` panel for panel (the card's precheck).
* F2 (REV-afb3199-01, ``scripts/msre_feedback_plant.py summary``): a 64-cell
  P6c run (p2 of 235U at 1 MW, meshes 64 and 32) whose summary passes V1-V9
  with the plan restricted to its units; driver records without an
  ``endf_h5`` block, with an empty one or a non-mapping fail V1 (``endf_h5
  missing``, exit 1), and the falsy ones also V7.
* F3 (REV-afb3199-02): ``compare_module`` gives the sha256 of
  ``scripts/msre_feedback_compare.py`` (hashlib here), each driver's
  ``compare_script_sha256`` and ``compare_differs``; a different or missing
  sha256 reads true and the summary still passes (reported, not judged).
* F4 (REV-2167730-01, ``scripts/msre_feedback_compare.py summary``, V5
  inline): a 64-cell m1 pair (235U, 1 MW, r_T 0) whose M/2 member is
  replaced by the M member's arrays with K_rho moved by a gain factor or a
  phase: 0.45 u passes, 0.6 u fails with every point listed at the limit
  0.5 u, ``next_mesh`` 1024; a pair without its M/2 member fails.

The card's mutants P2M1-P2M5 and the test author's own are killed here
(P2M4 on a scratch copy of the compare script); the record test needs the
gitignored ``00runs/`` records and skips without them.
"""
from __future__ import annotations

import cmath
import copy
import hashlib
import importlib.util
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
import yaml

from path_probe import readable_file
from test_msre_feedback_compare import CFG, MC, _clean_env, _env_guard

ROOT = Path(__file__).resolve().parents[1]
DIG_SCRIPT = ROOT / 'scripts' / 'msre_digitize.py'
PLANT_SCRIPT = ROOT / 'scripts' / 'msre_feedback_plant.py'
COMPARE_SCRIPT = ROOT / 'scripts' / 'msre_feedback_compare.py'
PLANT = ROOT / 'configs' / 'feedback' / 'msre_plant.yaml'
DATA = ROOT / 'configs' / 'feedback' / 'msre_digitized'
E2_FILES = ('e2_fig07', 'e2_fig12', 'e2_fig13', 'e2_fig14')
RENDER_SCHEMA = 'msrnoise-msre-digitize-render/1'
E2_PDF = ('NAT_MSREdynamicsTesting.pdf',
          'bce9fb798f4283f7239685a0d49529e9f8e7c8f0a23e331cd54a31c9ad75fff2')
E2_PRINTED_OFFSET = 102          # E2 PDF p. 8 is printed p. 110 (card)
RECORD_DIR = Path('feedback') / 'msre_digitize' / '2026-11-09'
RECORD_ENV = 'MSRNOISE_MSRE_DIGITIZE_RECORDS'
DRIVER_SRC = 'driver record in a run directory'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod            # dataclasses resolve the module by name
    spec.loader.exec_module(mod)
    return mod


MD = _load('msre_digitize_ocr01_s45', DIG_SCRIPT)
PL = _load('msre_feedback_plant_ocr01_s45', PLANT_SCRIPT)


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# =============================================================================
# F1: survey binds the render record
# =============================================================================
def _png(path: Path, w: int, h: int, level: int = 255) -> Path:
    """A uniform 8-bit grayscale PNG (no Pillow)."""
    def chunk(tag, data):
        return (struct.pack('>I', len(data)) + tag + data
                + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff))
    raw = b''.join(b'\x00' + bytes([level])*w for _ in range(h))
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 0, 0, 0, 0))
                     + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))
    return path


def _render(rdir: Path, pages, *, manifest=True, edit_manifest=None) -> dict:
    """Blank PNGs of the E2 pages (a distinct size each, so distinct sha256)
    and their manifest; returns the matching figure ``render`` block (pages
    in page order, as ``calibrate`` writes it)."""
    rdir.mkdir(parents=True, exist_ok=True)
    entries = []
    for i, pg in enumerate(pages):
        w, h = 40 + i, 30
        png = _png(rdir / f'e2_p{pg:03d}.png', w, h)
        entries.append(dict(source='E2', pdf_page=pg, printed_page=pg + E2_PRINTED_OFFSET,
                            png=png.name, png_sha256=_sha(png), png_size=[w, h],
                            command=f'pdftoppm -r 300 -png -f {pg} -l {pg} -singlefile'))
    block = dict(tool='pdftoppm', poppler_version='24.02.0', dpi=300,
                 pages=[{k: v for k, v in e.items() if k != 'source'}
                        for e in sorted(entries, key=lambda e: e['pdf_page'])])
    man = dict(schema=RENDER_SCHEMA, task='test author', created='2026-11-24T00:00:00+00:00',
               poppler_version='24.02.0', dpi=300,
               sources={'E2': dict(file=E2_PDF[0], sha256=E2_PDF[1])}, pages=entries)
    if edit_manifest is not None:
        edit_manifest(man)
    if manifest:
        (rdir / 'manifest.json').write_text(json.dumps(man), encoding='utf-8')
    return block


def _figure(tmp_path: Path, name: str, panel_pages, render: dict, *, unread=()) -> Path:
    """A read figure YAML: one panel per entry of ``panel_pages`` (ids q0,
    q1, ...) with one read point set; pages in ``unread`` add panels
    without point sets."""
    panels = [dict(id=f'q{i}', pdf_page=pg,
                   point_sets=[dict(id='a', points=[], reading={})])
              for i, pg in enumerate(panel_pages)]
    panels += [dict(id=f'u{i}', pdf_page=pg, point_sets=[]) for i, pg in enumerate(unread)]
    doc = dict(format=MD.SCHEMA, id=name, kind='figure', source=dict(id='E2'), panels=panels,
               render=render)
    p = tmp_path / f'{name}.yaml'
    p.write_text(yaml.safe_dump(doc, sort_keys=False), encoding='utf-8')
    return p


@pytest.fixture
def runs_root(tmp_path, monkeypatch):
    """The script's tree at tmp_path, so its 00runs/ guard accepts outputs there."""
    monkeypatch.setattr(MD, '_REPO', tmp_path)
    (tmp_path / '00runs').mkdir()
    return tmp_path / '00runs'


@pytest.fixture
def stub_survey(monkeypatch):
    """``load_gray`` and ``survey_panel`` replaced: each call records the
    panel id and the PNG it was given; the binding is what is tested."""
    calls = []
    monkeypatch.setattr(MD, 'load_gray', lambda path: Path(path).name)

    def survey(gray, panel):
        calls.append((panel['id'], gray))
        return dict(unexplained=0, template_candidates=[], residual_components=[], holes=[],
                    stored_points=0, png=gray)
    monkeypatch.setattr(MD, 'survey_panel', survey)
    return calls


def _survey(files, rdir, out) -> int:
    return MD.main(['survey', *[str(f) for f in files], '--render-dir', str(rdir),
                    '--output-dir', str(out)])


def test_render_schema_is_the_manifest_schema():
    assert MD.RENDER_SCHEMA == RENDER_SCHEMA


def test_survey_refuses_a_render_dir_without_a_manifest(tmp_path, runs_root, stub_survey, capsys):
    """F1 (P2M1b): blank PNGs equal to the figure's render record but no
    manifest: exit 2, no output directory, no panel surveyed."""
    rdir = tmp_path / 'render'
    render = _render(rdir, [8], manifest=False)
    f = _figure(tmp_path, 'syn', [8], render)
    out = runs_root / 'sv'
    assert _survey([f], rdir, out) == 2
    assert 'no render manifest' in capsys.readouterr().err
    assert not out.exists() and stub_survey == []


def _edit_page(key, value):
    def edit(man):
        man['pages'][0][key] = value
    return edit


@pytest.mark.parametrize('edit', [
    lambda m: m.update(poppler_version='23.08.0'),
    lambda m: m.update(dpi=150),
    _edit_page('printed_page', 8 + E2_PRINTED_OFFSET + 1),
    _edit_page('png_size', [30, 40]),
    _edit_page('command', 'pdftoppm -r 150 -png -f 8 -l 8 -singlefile'),
], ids=['poppler', 'dpi', 'printed_page', 'png_size', 'command'])
def test_survey_refuses_a_render_record_other_than_the_figures(tmp_path, runs_root, stub_survey,
                                                              capsys, edit):
    """F1 (P2M1): the manifest and its PNGs agree, but the record it gives
    differs from the figure's ``render`` block in one field (the PNG sha256
    still equal): exit 2 before the output directory is made."""
    rdir = tmp_path / 'render'
    render = _render(rdir, [8], edit_manifest=edit)
    f = _figure(tmp_path, 'syn', [8], render)
    out = runs_root / 'sv'
    assert _survey([f], rdir, out) == 2
    assert 'render record differs from the render directory' in capsys.readouterr().err
    assert not out.exists() and stub_survey == []


def test_survey_refuses_a_figure_png_sha256_other_than_the_manifests(tmp_path, runs_root,
                                                                   stub_survey):
    rdir = tmp_path / 'render'
    render = _render(rdir, [8])
    render['pages'][0]['png_sha256'] = '0'*64
    out = runs_root / 'sv'
    assert _survey([_figure(tmp_path, 'syn', [8], render)], rdir, out) == 2
    assert not out.exists() and stub_survey == []


def test_survey_refuses_a_page_the_manifest_lacks_and_a_changed_png(tmp_path, runs_root,
                                                                   stub_survey):
    """A figure page that the manifest does not list, and a PNG rewritten
    after the manifest (manifest and figure still agreeing), exit 2."""
    rdir = tmp_path / 'render'
    render = _render(rdir, [8, 9], edit_manifest=lambda m: m['pages'].pop(1))
    assert _survey([_figure(tmp_path, 'syn', [8, 9], render)], rdir, runs_root / 'a') == 2
    rdir2 = tmp_path / 'render2'
    render2 = _render(rdir2, [8])
    _png(rdir2 / 'e2_p008.png', 40, 30, level=254)
    assert _survey([_figure(tmp_path, 'syn2', [8], render2)], rdir2, runs_root / 'b') == 2
    assert not (runs_root / 'a').exists() and not (runs_root / 'b').exists()
    assert stub_survey == []


def test_survey_refuses_a_figure_without_a_render_block(tmp_path, runs_root, stub_survey, capsys):
    """REV-810f5cf-02 (V-O1): a figure with no ``render`` block is refused as
    unbound (exit 2, the binding's message, nothing written), not surveyed
    and not a crash after the output directory is made."""
    rdir = tmp_path / 'render'
    render = _render(rdir, [8])
    f = _figure(tmp_path, 'syn', [8], render)
    doc = yaml.safe_load(f.read_text(encoding='utf-8'))
    del doc['render']
    f.write_text(yaml.safe_dump(doc, sort_keys=False), encoding='utf-8')
    out = runs_root / 'sv'
    assert _survey([f], rdir, out) == 2
    err = capsys.readouterr().err
    assert 'render record differs from the render directory' in err and 'Traceback' not in err
    assert not out.exists() and stub_survey == []


def test_survey_binds_every_figure_before_surveying(tmp_path, runs_root, stub_survey):
    """Two figures, the first bound, the second not: nothing is surveyed
    and nothing written (the binding precedes the output directory)."""
    rdir = tmp_path / 'render'
    render = _render(rdir, [8])
    good = _figure(tmp_path, 'good', [8], render)
    bad_render = copy.deepcopy(render)
    bad_render['poppler_version'] = '24.02.1'
    bad = _figure(tmp_path, 'bad', [8], bad_render)
    out = runs_root / 'sv'
    assert _survey([good, bad], rdir, out) == 2
    assert not out.exists() and stub_survey == []


def test_survey_records_each_surveyed_page_png_sha256(tmp_path, runs_root, stub_survey):
    """F1 (P2M2): panels on pages 9, 8, 9 and an unread panel on page 10:
    every panel is surveyed on its own page's PNG; ``pages`` lists pages 8
    and 9 once each, in page order, with the PNG sha256 computed here."""
    rdir = tmp_path / 'render'
    render = _render(rdir, [9, 8, 10])
    f = _figure(tmp_path, 'syn', [9, 8, 9], render, unread=(10,))
    out = runs_root / 'sv'
    assert _survey([f], rdir, out) == 0
    rec = json.loads((out / 'survey.json').read_text(encoding='utf-8'))
    assert rec['format'] == 'msrnoise-msre-digitize-survey/1'
    assert rec['unexplained'] == 0 and rec['exit_code'] == 0
    entry = rec['files']['syn.yaml']
    assert set(entry) == {'sha256', 'panels', 'pages'}
    assert entry['sha256'] == _sha(f)
    assert entry['pages'] == [
        dict(pdf_page=8, png='e2_p008.png', png_sha256=_sha(rdir / 'e2_p008.png')),
        dict(pdf_page=9, png='e2_p009.png', png_sha256=_sha(rdir / 'e2_p009.png'))]
    assert stub_survey == [('q0', 'e2_p009.png'), ('q1', 'e2_p008.png'), ('q2', 'e2_p009.png')]
    assert {k: v['png'] for k, v in entry['panels'].items()} == {
        'q0': 'e2_p009.png', 'q1': 'e2_p008.png', 'q2': 'e2_p009.png'}


@pytest.mark.parametrize('stored,code', [([(100, 100), (200, 150)], 0), ([(100, 100)], 1)])
def test_survey_on_a_bound_render_equals_the_library_result(tmp_path, runs_root, monkeypatch,
                                                           stored, code):
    """A matching render surveys as before: the record's panel is
    ``survey_panel`` of the same drawing, the exit code 0 or 1."""
    pytest.importorskip('scipy.signal')
    from test_msre_digitized import SYM_C, _canvas, _stamp, _svpanel
    g = _canvas()
    _stamp(g, SYM_C, 100, 100)
    _stamp(g, SYM_C, 200, 150)
    monkeypatch.setattr(MD, 'load_gray', lambda p: g)
    rdir = tmp_path / 'render'
    render = _render(rdir, [8])
    panel = dict(_svpanel({'a': stored}), pdf_page=8, curves=[])
    panel['point_sets'][0]['reading'] = {}
    doc = dict(format=MD.SCHEMA, id='syn', kind='figure', source=dict(id='E2'), panels=[panel],
               render=render)
    f = tmp_path / 'syn.yaml'
    f.write_text(yaml.safe_dump(doc, sort_keys=False), encoding='utf-8')
    out = runs_root / 'sv'
    assert _survey([f], rdir, out) == code
    rec = json.loads((out / 'survey.json').read_text(encoding='utf-8'))
    want = json.loads(json.dumps(MD.survey_panel(g, copy.deepcopy(panel))))
    assert rec['files']['syn.yaml']['panels'] == {'syn': want}
    assert rec['unexplained'] == want['unexplained'] == (0 if code == 0 else 3)


# --- the card's precheck on the records (gitignored 00runs/) ------------------
def _records_root() -> Path | None:
    if os.environ.get(RECORD_ENV):
        cands = [Path(os.environ[RECORD_ENV])]
    else:
        cands = [ROOT / '00runs']
        try:
            p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                               capture_output=True, text=True, timeout=30, env=_clean_env())
            if p.returncode == 0:
                common = Path(p.stdout.strip())
                cands.append((common if common.is_absolute() else ROOT / common).resolve().parent
                             / '00runs')
        except (OSError, subprocess.SubprocessError):
            pass
    for c in cands:
        if readable_file(c / RECORD_DIR / 'survey-r5' / 'survey.json') \
                and readable_file(c / RECORD_DIR / 'render-r2' / 'manifest.json'):
            return c
    return None


def _same(a, b, path=''):
    """Equal structures; floats within 1e-12 relative."""
    if isinstance(a, dict) and isinstance(b, dict):
        assert set(a) == set(b), path
        for k in a:
            _same(a[k], b[k], f'{path}.{k}')
    elif isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f'{path}[{i}]')
    elif isinstance(a, float) or isinstance(b, float):
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0), (path, a, b)
    else:
        assert a == b, path


def test_survey_of_the_render_record_equals_survey_r5(runs_root):
    """The card's F1 precheck: ``survey`` of the four committed E2 files on
    the render record (``render-r2``, whose manifest and PNGs give each
    file's render block, checked here) exits 0 with nothing unexplained;
    every panel equals ``survey-r5``'s, and each page's sha256 is the PNG's."""
    pytest.importorskip('PIL')
    pytest.importorskip('scipy.signal')
    root = _records_root()
    if root is None:
        pytest.skip('MSRE digitizer records absent (gitignored 00runs/)')
    rdir = root / RECORD_DIR / 'render-r2'
    man = json.loads((rdir / 'manifest.json').read_text(encoding='utf-8'))
    by = {(p['source'], p['pdf_page']): p for p in man['pages']}
    docs = {n: yaml.safe_load((DATA / f'{n}.yaml').read_text(encoding='utf-8')) for n in E2_FILES}
    for n, d in docs.items():
        assert d['render']['poppler_version'] == man['poppler_version'] == '24.02.0'
        for r in d['render']['pages']:
            m = by[('E2', r['pdf_page'])]
            assert m['png_sha256'] == r['png_sha256'] == _sha(rdir / r['png']), (n, r['png'])
    out = runs_root / 'sv'
    assert MD.main(['survey', *[str(DATA / f'{n}.yaml') for n in E2_FILES],
                    '--render-dir', str(rdir), '--output-dir', str(out)]) == 0
    new = json.loads((out / 'survey.json').read_text(encoding='utf-8'))
    old = json.loads((root / RECORD_DIR / 'survey-r5' / 'survey.json').read_text(encoding='utf-8'))
    assert new['unexplained'] == old['unexplained'] == 0
    assert set(new['files']) == set(old['files']) == {f'{n}.yaml' for n in E2_FILES}
    for name, f in new['files'].items():
        assert f['sha256'] == old['files'][name]['sha256'] == _sha(DATA / name)
        _same(f['panels'], old['files'][name]['panels'], name)
        d = docs[name[:-5]]
        assert f['pages'] == [dict(pdf_page=r['pdf_page'], png=r['png'],
                                   png_sha256=_sha(rdir / r['png']))
                              for r in sorted(d['render']['pages'], key=lambda r: r['pdf_page'])]


# =============================================================================
# F2, F3: the P6c summary's endf_h5 binding and the compare module
# =============================================================================
@pytest.fixture(scope='module')
def p6c_p2(tmp_path_factory):
    """p2 of 235U at 1 MW, meshes 64 and 32, through ``run --plant``, and a
    stand-in P5c summary."""
    base = tmp_path_factory.mktemp('ocr01_s45_p6c') / '00runs'
    base.mkdir()
    runs = base / 'run'
    with _env_guard():
        code = PL.main(['run', '--config', str(CFG['235U']), '--plant', str(PLANT), '--cells', '64',
                        '--only', 'p2__235U__P1__N*', '--output-dir', str(runs),
                        '--host-label', 'test author ocr01 s45'])
    assert code == 0
    p5 = base / 'p5c'
    p5.mkdir()
    (p5 / 'summary.json').write_text(json.dumps(dict(readings={})), encoding='utf-8')
    return dict(base=base, runs=runs, p5=p5)


def _p6c_summary(fx, tmp_path, edit=None, split_edit=None) -> tuple[int, dict]:
    """``summary`` on a copy of the run whose driver record ``edit`` changes;
    the plan restricted to the run's units and V9's sha256 the stand-in's,
    so that every other check passes. With ``split_edit`` the M/2 unit moves
    to a second run directory with its own driver record (a copy listing
    that unit only, changed by ``split_edit``)."""
    base = tmp_path / '00runs'
    base.mkdir(exist_ok=True)
    runs = base / 'run'
    shutil.copytree(fx['runs'], runs)
    drivers = sorted(runs.glob('driver-*.json'))
    assert len(drivers) == 1
    d = json.loads(drivers[0].read_text())
    dirs = [runs]
    if split_edit is not None:
        lo = 'p2__235U__P1__N32'
        runs2 = base / 'run2'
        runs2.mkdir()
        shutil.move(str(runs / lo), str(runs2 / lo))
        d2 = copy.deepcopy(d)
        d2['runs'] = [e for e in d['runs'] if e['run_id'] == lo]
        d['runs'] = [e for e in d['runs'] if e['run_id'] != lo]
        assert len(d2['runs']) == 1 and d['runs']
        split_edit(d2)
        (runs2 / drivers[0].name).write_text(json.dumps(d2))
        dirs.append(runs2)
    if edit is not None:
        edit(d)
    drivers[0].write_text(json.dumps(d))
    present = {x.name for r in dirs for x in r.iterdir() if x.is_dir()}
    real = PL.plan_plant
    with pytest.MonkeyPatch.context() as mp, _env_guard():
        mp.setattr(PL, 'P5C_SUMMARY_SHA256', _sha(fx['p5'] / 'summary.json'))
        mp.setattr(PL, 'plan_plant',
                   lambda *a, **k: [u for u in real(*a, **k) if u.run_id in present])
        code = PL.main(['summary', '--runs', *[str(r) for r in dirs], '--output-dir',
                        str(base / 's'), '--p5c-summary', str(fx['p5'])])
    return code, json.loads((base / 's' / 'summary.json').read_text())


def test_p6c_summary_base_passes_and_reports_the_compare_module(p6c_p2, tmp_path):
    """With the driver's endf_h5 block every check passes (exit 0); the
    compare module is this tree's file (sha256 here), the driver's equal,
    ``compare_differs`` false, not judged (P2M5c)."""
    assert Path(PL.mfc.__file__).resolve() == COMPARE_SCRIPT.resolve()
    code, s = _p6c_summary(p6c_p2, tmp_path)
    assert code == 0 and s['passed'] is True
    assert {k: c['passed'] for k, c in s['checks'].items()} == {f'V{i}': True for i in range(1, 10)}
    drv = json.loads(next(p6c_p2['runs'].glob('driver-*.json')).read_text())
    assert set(drv['endf_h5']) == {'235U'}
    assert s['checks']['V1']['endf_h5'] == {
        '235U': [json.dumps(drv['endf_h5']['235U'], sort_keys=True)]}
    here = _sha(COMPARE_SCRIPT)
    assert drv['compare_script_sha256'] == here
    assert s['compare_module'] == dict(
        summarizing_sha256=here, judged=False,
        drivers=[dict(source=DRIVER_SRC, compare_script_sha256=here, compare_differs=False)])


@pytest.mark.parametrize('block,falsy', [
    ('absent', True), (None, True), ({}, True), ([], True), ('', True),
    ('match', False), (['235U'], False)],
    ids=['absent', 'none', 'empty-dict', 'empty-list', 'empty-str', 'str', 'list'])
def test_p6c_summary_v1_fails_a_driver_without_an_endf_h5_block(p6c_p2, tmp_path, block, falsy):
    """F2 (P2M3, P2M3b, P2M3c): an absent, null, empty or non-mapping
    ``endf_h5`` fails V1 with ``endf_h5 missing`` (exit 1, no crash); the
    falsy ones are also listed by V7 among the driver keys; every other
    check still passes."""
    def edit(d):
        if block == 'absent':
            del d['endf_h5']
        else:
            d['endf_h5'] = copy.deepcopy(block)
    code, s = _p6c_summary(p6c_p2, tmp_path, edit)
    assert code == 1 and s['passed'] is False
    assert s['checks']['V1']['passed'] is False
    assert s['checks']['V1']['failures'] == [dict(driver=DRIVER_SRC, mismatched=['endf_h5 missing'])]
    assert s['checks']['V1']['endf_h5'] == {}
    v7 = s['checks']['V7']
    if falsy:
        assert v7['passed'] is False
        assert v7['failures'] == [dict(driver=DRIVER_SRC, missing=['endf_h5'])]
    else:
        assert v7['passed'] is True and v7['failures'] == []
    assert all(c['passed'] for k, c in s['checks'].items() if k not in ('V1', 'V7'))


def test_p6c_summary_v1_still_judges_each_endf_h5_status(p6c_p2, tmp_path):
    """A block with an unaccepted status fails V1 naming the fuel, not as
    missing; V7 passes (the block is there)."""
    def edit(d):
        d['endf_h5']['235U']['status'] = 'mismatch'
    code, s = _p6c_summary(p6c_p2, tmp_path, edit)
    assert code == 1
    assert s['checks']['V1']['failures'] == [dict(driver=DRIVER_SRC, mismatched=['endf_h5 235U'])]
    assert s['checks']['V7']['passed'] is True


@pytest.mark.parametrize('value', ['0'*64, None, 'absent'], ids=['other', 'null', 'absent'])
def test_p6c_summary_compare_differs_is_reported_not_judged(p6c_p2, tmp_path, value):
    """F3 (P2M5, P2M5b): a driver on another compare module (or with none
    recorded) reads ``compare_differs`` true, and the summary still passes
    (exit 0, every check passed)."""
    def edit(d):
        if value == 'absent':
            del d['compare_script_sha256']
        else:
            d['compare_script_sha256'] = value
    code, s = _p6c_summary(p6c_p2, tmp_path, edit)
    assert code == 0 and s['passed'] is True
    assert all(c['passed'] for c in s['checks'].values())
    assert s['compare_module'] == dict(
        summarizing_sha256=_sha(COMPARE_SCRIPT), judged=False,
        drivers=[dict(source=DRIVER_SRC, compare_script_sha256=None if value == 'absent' else value,
                      compare_differs=True)])


def test_p6c_summary_compare_module_lists_every_driver(p6c_p2, tmp_path):
    """REV-810f5cf-02 (V-O7): two driver records (the units split over two
    run directories), the second on another compare module: both listed in
    order, false then true; the summary passes."""
    def other(d):
        d['compare_script_sha256'] = '1'*64
    code, s = _p6c_summary(p6c_p2, tmp_path, split_edit=other)
    assert code == 0 and s['passed'] is True
    here = _sha(COMPARE_SCRIPT)
    assert s['compare_module'] == dict(summarizing_sha256=here, judged=False, drivers=[
        dict(source=DRIVER_SRC, compare_script_sha256=here, compare_differs=False),
        dict(source=DRIVER_SRC, compare_script_sha256='1'*64, compare_differs=True)])


# =============================================================================
# F4: V5 of the unchanged compare script (inline in summary_command)
# =============================================================================
PAIR = ('m1__235U__P1__rT0__N64', 'm1__235U__P1__rT0__N32')


@pytest.fixture(scope='module')
def p5c_pair(tmp_path_factory):
    """The m1 pair (235U, 1 MW, r_T 0) at 64 and 32 cells through the
    compare script's ``run``; the summary of the identical pair (the M
    member's arrays copied into M/2) gives the curves' u."""
    base = tmp_path_factory.mktemp('ocr01_s45_p5c') / '00runs'
    base.mkdir()
    runs = base / 'run'
    with _env_guard():
        code = MC.main(['run', '--config', str(CFG['235U']), '--cells', '64',
                        '--only', 'm1__235U__P1__rT0__N*', '--output-dir', str(runs),
                        '--host-label', 'test author ocr01 s45'])
    assert code == 0
    assert sorted(x.name for x in runs.iterdir() if x.is_dir()) == sorted(PAIR)
    fx = dict(base=base, runs=runs)
    v5, rd = _v5(fx, base / 'same', lambda K: K)
    r1 = rd[PAIR[0]]['r1']
    fx.update(v5_same=v5, u={c['quantity']: c['u'] for c in r1},
              points={p['omega_model'] for c in r1 for p in c['points']},
              n_points={c['quantity']: sum(not p['excluded_v6'] for p in c['points']) for c in r1})
    return fx


def _v5(fx, where: Path, move, pair=PAIR) -> tuple[dict, dict]:
    """``summary`` on a copy of the pair whose M/2 result holds the M
    member's arrays with K_rho moved (``move=None`` removes M/2)."""
    where.mkdir(parents=True)
    runs = where / 'run'
    shutil.copytree(fx['runs'], runs)
    hi, lo = (runs / r for r in pair)
    if move is None:
        shutil.rmtree(lo)
    else:
        with np.load(hi / 'result.npz', allow_pickle=False) as z:
            arr = {k: z[k] for k in z.files}
        arr['K_rho'] = move(arr['K_rho'])
        np.savez(lo / 'result.npz', **arr)
    with _env_guard():
        MC.main(['summary', '--runs', str(runs), '--output-dir', str(where / 's')])
    s = json.loads((where / 's' / 'summary.json').read_text())
    return s['checks']['V5'], s['readings']


def test_v5_identical_pair_passes(p5c_pair):
    v5 = p5c_pair['v5_same']
    assert v5['passed'] is True and v5['failures'] == [] and v5['next_mesh'] is None
    assert v5['n_pairs'] == 1 and v5['mesh_M'] == 64
    row = v5['pairs'][0]
    assert row['pair'] == ['m1', '235U', 1.0, 0.0] and row['runs'] == {'M': PAIR[0], 'M/2': PAIR[1]}
    assert row['worst_ratio'] == 0.0 and row['n_failures'] == 0
    assert row['n_judged'] >= sum(p5c_pair['n_points'].values())
    u = p5c_pair['u']
    assert set(u) == {'gain', 'phase'} and u['gain'] >= 0.015 and u['phase'] >= 2.0
    assert min(p5c_pair['n_points'].values()) >= 10


@pytest.mark.parametrize('frac,passes', [(0.45, True), (0.6, False)])
@pytest.mark.parametrize('quantity', ['gain', 'phase'])
def test_v5_judges_the_pair_difference_at_half_u(p5c_pair, tmp_path, quantity, frac, passes):
    """F4 (P2M4): every point of one curve moved by frac x u (gain: K_rho
    times 10^(frac u); phase: times exp(i frac u deg)); |K_rho| shape and
    the other curve unchanged. 0.45 u passes (worst ratio 0.9); 0.6 u fails
    with every point of the curve listed at lim = 0.5 u, ``next_mesh``
    1024 (the ladder's next mesh above 64)."""
    u = p5c_pair['u'][quantity]
    if quantity == 'gain':
        fac = 10.0**(frac*u)
    else:
        fac = cmath.exp(1j*math.radians(frac*u))
    v5, _ = _v5(p5c_pair, tmp_path / '00runs' / 'v5', lambda K: K*fac)
    row = v5['pairs'][0]
    assert row['worst_ratio'] == pytest.approx(frac/0.5, rel=1e-6)
    if passes:
        assert v5['passed'] is True and v5['failures'] == [] and v5['next_mesh'] is None
        assert row['n_failures'] == 0
        return
    assert v5['passed'] is False and v5['next_mesh'] == 1024
    assert row['n_failures'] == p5c_pair['n_points'][quantity]
    (f,) = v5['failures']
    assert f['pair'] == ['m1', '235U', 1.0, 0.0] and f['n_failures'] == row['n_failures']
    for item in f['failures']:
        assert item['curve'].split('/')[1] == quantity
        assert item['lim'] == 0.5*u
        assert item['d'] == pytest.approx(frac*u, rel=1e-6)


def test_v5_fails_a_pair_without_its_m2_member(p5c_pair, tmp_path):
    v5, _ = _v5(p5c_pair, tmp_path / '00runs' / 'v5', None)
    assert v5['passed'] is False and v5['next_mesh'] == 1024
    assert v5['failures'] == [dict(pair=['m1', '235U', 1.0, 0.0],
                                   reason='a mesh of the pair is missing')]
    assert v5['pairs'] == [dict(pair=['m1', '235U', 1.0, 0.0], status='incomplete',
                                runs={'M': PAIR[0]})]


def _vertex(x, y) -> float:
    """Vertex abscissa of the parabola through three points."""
    a, b = (x[1] - x[0])*(y[1] - y[2]), (x[1] - x[2])*(y[1] - y[0])
    return x[1] - 0.5*((x[1] - x[0])*a - (x[1] - x[2])*b)/(a - b)


@pytest.mark.parametrize('frac,passes', [(0.45, True), (0.6, False)])
def test_v5_judges_omega_pk_at_half_the_omega_floor(p5c_pair, tmp_path, frac, passes):
    """REV-810f5cf-03 (V-O10): |K_rho| of M/2 changed at the grid point right
    of the peak only (no curve point there), so that the parabola vertex
    through the peak and its neighbors moves by frac x 0.01 decade: 0.45
    passes, 0.6 fails on omega_pk alone at lim = 0.005 decade."""
    from scipy.optimize import brentq
    with np.load(p5c_pair['runs'] / PAIR[0] / 'result.npz', allow_pickle=False) as z:
        omega, K = z['omega'], z['K_rho']
    mag = np.abs(K)
    sel = np.flatnonzero((omega >= MC.PEAK_WINDOW[0]) & (omega <= MC.PEAK_WINDOW[1]))
    i = int(sel[np.argmax(mag[sel])])
    j = i + 1
    points = p5c_pair['points']
    assert float(omega[j]) not in points and float(omega[i]) not in points
    x, y = np.log10(omega[i - 1:i + 2]), np.log10(mag[i - 1:i + 2])
    target = _vertex(x, y) + frac*0.01
    y2 = brentq(lambda t: _vertex(x, [y[0], y[1], t]) - target, y[2], y[1] - 1e-9, xtol=1e-15)

    def move(k):
        k = k.copy()
        k[j] *= 10.0**(y2 - y[2])
        return k
    v5, rd = _v5(p5c_pair, tmp_path / '00runs' / 'v5', move)
    pk = (rd[PAIR[0]]['model']['peak'], rd[PAIR[1]]['model']['peak'])
    assert pk[0]['index'] == pk[1]['index'] == i
    assert math.log10(pk[1]['omega']/pk[0]['omega']) == pytest.approx(frac*0.01, rel=1e-6)
    row = v5['pairs'][0]
    assert row['worst_ratio'] == pytest.approx(frac/0.5, rel=1e-6)
    if passes:
        assert v5['passed'] is True and row['n_failures'] == 0
        return
    assert v5['passed'] is False and row['n_failures'] == 1
    (item,) = v5['failures'][0]['failures']
    assert item['item'] == 'omega_pk' and item['lim'] == 0.5*0.01
    assert item['d'] == pytest.approx(frac*0.01, rel=1e-6)


PAIR_E3 = ('m1__233U__P8__rT0__N64', 'm1__233U__P8__rT0__N32')


@pytest.fixture(scope='module')
def p5c_e3(tmp_path_factory):
    """The 233U pair at 8 MW (the E3 tables' power) at 64 and 32 cells."""
    base = tmp_path_factory.mktemp('ocr01_s45_e3') / '00runs'
    base.mkdir()
    runs = base / 'run'
    with _env_guard():
        code = MC.main(['run', '--config', str(CFG['233U']), '--cells', '64',
                        '--only', 'm1__233U__P8__rT0__N*', '--output-dir', str(runs),
                        '--host-label', 'test author ocr01 s45'])
    assert code == 0
    fx = dict(base=base, runs=runs)
    _, rd = _v5(fx, base / 'same', lambda k: k, PAIR_E3)
    fx['e3'] = rd[PAIR_E3[0]]['e3']
    fx['points'] = {p['omega_model'] for c in rd[PAIR_E3[0]]['r1'] for p in c['points']}
    return fx


@pytest.mark.parametrize('frac,passes', [(0.45, True), (0.6, False)])
def test_v5_judges_the_e3_phases_at_half_s(p5c_e3, tmp_path, frac, passes):
    """REV-810f5cf-03 (V-O9): K_rho of M/2 rotated by frac x s at each E3
    table frequency only (|K_rho| unchanged, no curve point there): 0.45
    passes, 0.6 fails on the three E3 items alone at lim = 0.5 s."""
    e3 = p5c_e3['e3']
    assert len(e3) == 3
    with np.load(p5c_e3['runs'] / PAIR_E3[0] / 'result.npz', allow_pickle=False) as z:
        omega = z['omega']
    idx = {}
    for t in e3:
        k = int(np.argmin(np.abs(omega - t['omega'])))
        assert abs(omega[k] - t['omega']) <= 1e-12*t['omega']
        idx[t['key']] = (k, t['source_phase']['s'])
    assert not p5c_e3['points'] & {float(omega[k]) for k, _ in idx.values()}

    def move(K):
        K = K.copy()
        for k, s in idx.values():
            K[k] *= cmath.exp(1j*math.radians(frac*s))
        return K
    v5, _ = _v5(p5c_e3, tmp_path / '00runs' / 'v5', move, PAIR_E3)
    new = [f for g in v5['failures'] for f in g.get('failures', [])]
    assert v5['pairs'][0]['worst_ratio'] == pytest.approx(frac/0.5, rel=1e-6)
    if passes:
        assert v5['passed'] is True and new == []
        return
    assert v5['passed'] is False
    assert sorted(f['curve'] for f in new) == sorted(idx)
    for f in new:
        k, s = idx[f['curve']]
        assert f['lim'] == 0.5*s and f['d'] == pytest.approx(frac*s, rel=1e-6)
