"""TASK-20261124-03 P3: the MSRE void replication, its digitizer and the pressure reading
(OCR-20261123-01 S4 findings S4-08 to S4-12).

References are built here from the card, never from the scripts' outputs:

* V1 (REV-73db0c7-01, ``refit``): B3's least-squares slope recomputed with numpy from the
  review's all-negative V0 = 0 set (alpha null, ``b_positive`` false, a reason); an exact line
  ``dV = sqrt(N)`` (``R_min`` exactly 0: ratios null with a reason); B2's estimators null with a
  reason where their denominator is not positive, ``u_alpha`` null where a central-difference
  step leaves the domain; ``refit`` on a staged copy of the digitized set whose V0 = 0 ordinates
  are the review's writes strict JSON, and a reading left non-finite exits 2 with nothing
  written.
* V2 (REV-73db0c7-01, digitizer ``survey``): blank 2544 x 3300 renders and manifests written
  here (hashlib sha256); an unbound render (the review's blank page, a changed PNG, a page the
  manifest lacks, no manifest, a YAML without its render record) exits 2 before anything is
  written; a bound one surveys and records each PNG's sha256 and the manifest's.
* V3 (REV-73db0c7-02, -04, -05): ``check_document`` on staged copies of the committed YAMLs;
  each staging fails exactly its new DG-1 item (page, printed page, URL against
  ``configs/void/msre_printed.yaml``, at least one panel with data, no panel ``pending``, one bar
  end per hint, each of a stored point) and the committed files fail none.
* V6, V7 (REV-c5f99a0-01, -02): a repeated RC unit id exits 2; an unplanned unit fails V-C9 and
  the summary exits 1; ``--procs 0`` exits 2 before the output directory (``model``,
  ``closed-loop``).
* V8, V9 (REV-0a0555d-01, -02): a closed-loop chunk run on a copy of the config records the
  copy under ``actual_path`` (tree-relative or scrubbed, derived here); completeness judges
  ``path`` and the sha256 only; the RD summary's driver block carries ``mesh_M``.
* V10 (REV-7b5631a-01): a null R2 ``V_M1`` enters Q3 as unavailable with the reason "R2 V_M1
  unavailable"; CP-J3 and CP-J5 pass on it, and CP-J5 refuses a bare null.

The card's mutants P3M1-P3M10 and the implementer's and test author's own are killed here.
Every test runs without the gitignored ``00runs/`` records.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

import test_msre_void_pressure as TP
import test_msre_void_replication_rc as TRC
import test_msre_void_replication_rd as TRD

ROOT = Path(__file__).resolve().parents[1]
REPL_SCRIPT = ROOT / 'scripts' / 'msre_void_replication.py'
DIG_SCRIPT = ROOT / 'scripts' / 'msre_void_digitize.py'
DIGITIZED = ROOT / 'configs' / 'void' / 'msre_digitized'
PRINTED = ROOT / 'configs' / 'void' / 'msre_printed.yaml'
CL_CFG = ROOT / 'configs' / 'void' / 'msre_void_closed_loop.yaml'
IDS = ('tm2315_fig04', 'tm2315_fig07', 'tm2315_fig08', 'tm2315_fig10',
       'tm2318_fig03a', 'tm2318_fig09', 'tm2318_fig11')
#: the review's all-negative V0 = 0 set (S4-08): N = 3.7e-6 x, x the Fig. 10 abscissas
REV_X = (0.000728, 0.000835, 0.001923, 0.004548, 0.013536, 0.044645)
REV_DV = (-0.0005, -0.0006, -0.0007, -0.0008, -0.0009, -0.0010)
PAGE_W, PAGE_H = 2544, 3300          # a 300 dpi letter page, as the committed renders
RENDER_SCHEMA = 'msrnoise-msre-void-digitize-render/1'
V_M1_UNAV = dict(status='unavailable', reason='R2 V_M1 unavailable')


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


R = _load('msre_void_replication_ocr01_s45', REPL_SCRIPT)
D = _load('msre_void_digitize_ocr01_s45', DIG_SCRIPT)


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _strict(text):
    """json.loads that refuses NaN and +-Infinity."""
    def refuse(c):
        raise ValueError(f'non-strict JSON constant {c}')
    return json.loads(text, parse_constant=refuse)


def _own_tree_path(p: Path) -> str:
    """The tree-relative path of p, else p with the repository and home scrubbed."""
    p = Path(p).resolve()
    try:
        return p.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        s = str(p).replace(str(ROOT.resolve()), '<repo>')
        home = os.environ.get('HOME')
        return s.replace(home, '<home>') if home else s


# =============================================================================
# V1: B3 and B2 nulls, strict refit record
# =============================================================================
def _own_b3(N, dV):
    """B3 by numpy: the unconstrained least-squares line dV = b s + c (s = sqrt N), V0 = -c
    clamped to [0, 0.3], then the slope through V0: b = sum (dV + V0) s / sum s^2."""
    s = np.sqrt(np.asarray(N, dtype=float))
    A = np.column_stack([s, np.ones_like(s)])
    (b_free, c), *_ = np.linalg.lstsq(A, np.asarray(dV, dtype=float), rcond=None)
    v0 = min(max(-c, 0.0), 0.3)
    b = float(((np.asarray(dV) + v0) * s).sum() / (s * s).sum())
    r = float(((np.asarray(dV) + v0 - b * s) ** 2).sum())
    return b, v0, r


def test_b3_review_set_gives_null_alpha_with_a_reason():
    N = [3.7e-6 * x for x in REV_X]
    out = R.b3_fit(N, list(REV_DV))
    b, v0, r = _own_b3(N, REV_DV)
    assert b < 0 and abs(out['b'] - b) <= 1e-9 * abs(b)
    assert abs(out['V0'] - v0) <= 1e-12 and abs(out['R_min'] - r) <= 1e-9 * r
    assert out['alpha'] is None and out['b_positive'] is False
    assert 'b is not positive' in out['reason']
    assert 'R_min' not in out['reason']                    # R_min > 0 here: ratios are numbers
    assert out['ratio_R0_over_Rmin'] > 0 and math.isfinite(out['ratio_R0p1_over_Rmin'])
    _strict(json.dumps(out, allow_nan=False))


def test_b3_exact_line_has_null_ratios_with_a_reason():
    """N = 1, 4, 9 and dV = sqrt(N): b = 1 exactly, V0 = 0, R_min exactly 0."""
    out = R.b3_fit([1.0, 4.0, 9.0], [1.0, 2.0, 3.0])
    assert out['R_min'] == 0.0 and out['b'] == 1.0 and out['alpha'] == 1.0
    assert out['b_positive'] is True
    assert out['ratio_R0_over_Rmin'] is None and out['ratio_R0p1_over_Rmin'] is None
    assert 'R_min is zero' in out['reason'] and 'b is not' not in out['reason']
    _strict(json.dumps(out, allow_nan=False))


def test_b3_defined_fit_carries_no_reason():
    N = [3.7e-6 * x for x in REV_X]
    dV = [0.0 - 0.0005 + math.sqrt(n / 4.4e-6) * (1 + 0.03 * (-1) ** i) for i, n in enumerate(N)]
    out = R.b3_fit(N, dV)
    assert out['b'] > 0 and 'reason' not in out
    assert abs(out['alpha'] - 1.0 / out['b'] ** 2) <= 1e-15 * out['alpha']
    assert all(isinstance(out[k], float) and math.isfinite(out[k])
               for k in ('ratio_R0_over_Rmin', 'ratio_R0p1_over_Rmin'))


def test_alpha_estimators_undefined_denominators_are_nan_not_raised():
    est = R.alpha_estimators([1e-6, 2e-6, 3e-6], [0.0, 0.0, 0.0])
    assert set(est) == {'ls_in_V', 'N_on_V2', 'sqrtN_on_V'}
    assert all(math.isnan(v) for v in est.values())
    est = R.alpha_estimators([1e-6, 4e-6], [-0.01, 0.002])        # sum V sqrt N < 0 only
    assert math.isnan(est['ls_in_V'])
    assert est['N_on_V2'] > 0 and est['sqrtN_on_V'] > 0


def _ps(xs, vs, ux=2.5e-4, uy=1.4e-3):
    return dict(points=[dict(x_value=x, y_value=v, ambiguous=False) for x, v in zip(xs, vs)],
                reading=dict(uncertainty=dict(x=ux, y=uy)))


def test_b2_null_estimator_carries_its_reason():
    out = R._b2_one(_ps(REV_X, REV_DV), '4.34 x 10^-6', 3.7e-6, False)['estimators']
    e = out['ls_in_V']
    assert e['alpha'] is None and e['u_alpha'] is None and e['word'] is None
    assert e['difference'] is None and e['factor'] is None
    assert 'sum V sqrt(N) is not positive' in e['reason']
    for k in ('N_on_V2', 'sqrtN_on_V'):          # sum V^4 and sum V^2 > 0: numbers, no reason
        assert math.isfinite(out[k]['alpha']) and math.isfinite(out[k]['u_alpha'])
        assert 'reason' not in out[k]
    _strict(json.dumps(out, allow_nan=False))


def test_b2_u_alpha_null_when_a_step_leaves_the_domain():
    """sum V sqrt(N) = 1e-12 > 0, but a 1e-6 u_V step on the first V makes it negative."""
    out = R._b2_one(_ps([1.0, 1.0], [1e-12, 0.0], ux=0.0, uy=1.0), '4.34 x 10^-6', 1.0,
                    False)['estimators']
    e = out['ls_in_V']
    assert e['alpha'] == pytest.approx((2.0 / 1e-12) ** 2, rel=1e-12)
    assert e['u_alpha'] is None and e['difference_u'] is None and e['word'] is None
    assert e['reason'].startswith('u_alpha null')
    _strict(json.dumps(out, allow_nan=False))


def _stage_digitized(tmp_path, fn):
    d = tmp_path / 'dig'
    shutil.copytree(DIGITIZED, d)
    doc = yaml.safe_load((d / 'tm2315_fig10.yaml').read_text())
    fn(doc)
    (d / 'tm2315_fig10.yaml').write_text(yaml.safe_dump(doc, sort_keys=False))
    return d


def _v0_0_negative(doc):
    ps = next(p for p in doc['panels'][0]['point_sets'] if p['id'] == 'v0_0')
    assert len(ps['points']) == 6
    for p, v in zip(ps['points'], REV_DV):
        p['y_value'] = v


def test_refit_on_the_review_set_writes_strict_json(tmp_path):
    d = _stage_digitized(tmp_path, _v0_0_negative)
    out = tmp_path / '00runs' / 'refit'
    assert R.main(['refit', '--digitized-dir', str(d), '--output-dir', str(out)]) == 0
    raw = (out / 'readings.json').read_text()
    assert 'NaN' not in raw and 'Infinity' not in raw
    rd = _strict(raw)['readings']
    for tag in ('all', 'unflagged'):
        f = rd['B3']['fits'][tag]
        assert f['alpha'] is None and f['b_positive'] is False and f['b'] < 0
        assert 'b is not positive' in f['reason']
        e = rd['B2']['sets']['v0_0'][tag]['estimators']['ls_in_V']
        assert e['alpha'] is None and 'not positive' in e['reason']
    man = json.loads((out / 'manifest.json').read_text())
    assert man['artifacts']['readings.json'] == _sha(out / 'readings.json')


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -float('inf')])
def test_refit_refuses_a_non_finite_reading_and_writes_nothing(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(R, 'compute_rb', lambda dig, loaded: dict(B1=dict(x=bad)))
    out = tmp_path / '00runs' / 'refit'
    assert R.main(['refit', '--output-dir', str(out)]) == 2
    assert not out.exists()


# =============================================================================
# V2: survey binds the render
# =============================================================================
def _blank_png(path: Path, level=255) -> Path:
    """A blank 8-bit grayscale page written with the standard library (zlib), so the
    refusal tests run without Pillow (the CI venv has only the ``[test]`` extra)."""
    import struct
    import zlib

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack('>I', len(data)) + tag + data
                + struct.pack('>I', zlib.crc32(tag + data) & 0xFFFFFFFF))

    row = b'\x00' + bytes([level]) * PAGE_W          # filter type 0, then the row
    ihdr = struct.pack('>IIBBBBB', PAGE_W, PAGE_H, 8, 0, 0, 0, 0)
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr)
                     + chunk(b'IDAT', zlib.compress(row * PAGE_H, 9)) + chunk(b'IEND', b''))
    return path


def _render_dir(rdir: Path, *, level=255, manifest_entry=None, write_manifest=True):
    """A render directory with a blank page 41 of TM2318 and its manifest; returns the
    figure ``render`` block a YAML read on it carries."""
    rdir.mkdir(parents=True)
    png = _blank_png(rdir / 'tm2318_p041.png', level)
    ent = dict(source='TM2318', pdf_page=41, printed_page=41, png=png.name,
               png_sha256=_sha(png), png_size=[PAGE_W, PAGE_H],
               command='pdftoppm -r 300 -png -f 41 -l 41 -singlefile')
    if manifest_entry is not None:
        ent = manifest_entry(ent)
    man = dict(schema=RENDER_SCHEMA, poppler_version='24.02.0', dpi=300,
               pages=[] if ent is None else [ent])
    if write_manifest:
        (rdir / 'manifest.json').write_text(json.dumps(man), encoding='utf-8')
    block = dict(tool='pdftoppm', poppler_version='24.02.0', dpi=300,
                 pages=[] if ent is None else [{k: v for k, v in ent.items() if k != 'source'}])
    return block


def _fig11_copy(tmp_path: Path, render=None, drop_render=False) -> Path:
    doc = yaml.safe_load((DIGITIZED / 'tm2318_fig11.yaml').read_text())
    if render is not None:
        doc['render'] = render
    if drop_render:
        doc.pop('render')
    p = tmp_path / 'in' / 'tm2318_fig11.yaml'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(doc, sort_keys=False))
    return p


def test_survey_on_a_bound_render_records_each_png_sha256(tmp_path):
    pytest.importorskip('PIL')      # the survey itself reads the page with Pillow
    block = _render_dir(tmp_path / 'render')
    spec = _fig11_copy(tmp_path, render=block)
    out = tmp_path / '00runs' / 'survey'
    assert D.cmd_survey([str(spec)], str(tmp_path / 'render'), str(out)) == 0
    rec = json.loads((out / 'survey.json').read_text())
    f = rec['files']['tm2318_fig11.yaml']
    assert f['png_sha256'] == {'tm2318_p041.png': _sha(tmp_path / 'render' / 'tm2318_p041.png')}
    assert rec['render_manifest_sha256'] == _sha(tmp_path / 'render' / 'manifest.json')
    assert f['sha256'] == _sha(spec) and rec['unexplained'] == 0
    assert (out / 'manifest.json').is_file()


def _refused(tmp_path, spec, rdir, match):
    out = tmp_path / '00runs' / 'survey'
    with pytest.raises(D.UsageError, match=match):
        D.cmd_survey([str(spec)], str(rdir), str(out))
    assert not out.exists()
    out2 = tmp_path / '00runs' / 'survey-cli'
    assert D.main(['survey', str(spec), '--render-dir', str(rdir), '--output-dir', str(out2)]) == 2
    assert not out2.exists()


def test_survey_refuses_the_reviews_blank_page(tmp_path):
    """The committed fig11 (read on the real page) against a blank page 41 whose manifest is
    complete and true: the render records differ (P1 of probe_s4_09)."""
    _render_dir(tmp_path / 'render')
    _refused(tmp_path, DIGITIZED / 'tm2318_fig11.yaml', tmp_path / 'render',
             'render record differs')


def test_survey_refuses_a_png_changed_after_the_manifest(tmp_path):
    """The manifest and the YAML agree (the committed record), the PNG on disk is blank."""
    want = yaml.safe_load((DIGITIZED / 'tm2318_fig11.yaml').read_text())['render']['pages'][0]
    _render_dir(tmp_path / 'render', manifest_entry=lambda e: dict(e, png_sha256=want['png_sha256']))
    _refused(tmp_path, DIGITIZED / 'tm2318_fig11.yaml', tmp_path / 'render',
             'sha256 differs from the render manifest')


def test_survey_refuses_a_page_the_manifest_lacks(tmp_path):
    block = _render_dir(tmp_path / 'render', manifest_entry=lambda e: None)
    spec = _fig11_copy(tmp_path, render=block)
    _refused(tmp_path, spec, tmp_path / 'render', 'not rendered')


def test_survey_refuses_a_render_without_manifest(tmp_path):
    block = _render_dir(tmp_path / 'render', write_manifest=False)
    spec = _fig11_copy(tmp_path, render=block)
    _refused(tmp_path, spec, tmp_path / 'render', 'no render manifest')


def test_survey_refuses_a_yaml_without_its_render_record(tmp_path):
    _render_dir(tmp_path / 'render')
    spec = _fig11_copy(tmp_path, drop_render=True)
    _refused(tmp_path, spec, tmp_path / 'render', 'render record differs')


# =============================================================================
# V3: DG-1 binding items
# =============================================================================
def _printed_urls():
    """The source URLs of the transcription (configs/void/msre_printed.yaml), not the tool."""
    return {sid: s['url'] for sid, s in yaml.safe_load(PRINTED.read_text())['sources'].items()}


def _dg1(tmp_path, fid, edit=None, tag='x'):
    doc = yaml.safe_load((DIGITIZED / f'{fid}.yaml').read_text())
    if edit is not None:
        edit(doc)
    p = tmp_path / tag / f'{fid}.yaml'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(doc, sort_keys=False))
    ck = D._Checker()
    D.check_document(ck, p, None)
    items = [(i['criterion'], i['item'], i['ok']) for i in ck.items]
    return items, sorted((c, it) for c, it, ok in items if not ok)


NEW_ITEMS = ('source url pinned', 'figure page among the panel pages and rendered',
             'figure printed page from the pin offset', 'at least one panel with data')


@pytest.mark.parametrize('fid', IDS)
def test_committed_yamls_pass_every_new_dg1_item(tmp_path, fid):
    items, fails = _dg1(tmp_path, fid)
    assert fails == []
    names = {it for c, it, ok in items if c == 'DG-1'}
    for n in NEW_ITEMS:
        assert n in names, n
    doc = yaml.safe_load((DIGITIZED / f'{fid}.yaml').read_text())
    for p in doc['panels']:
        assert f'panel {p["id"]} not pending' in names
    assert doc['source']['url'] == _printed_urls()[doc['source']['id']]
    # printed page = PDF page for both reports (offset 0, card S4-09)
    assert doc['figure']['printed_page'] == doc['figure']['pdf_page']


def _set_fig(**kw):
    return lambda d: d['figure'].update(kw)


STAGINGS = {
    # a rendered TM2315 page that is not the panel's page (printed page kept consistent)
    'figure page not a panel page': ('tm2315_fig04', _set_fig(pdf_page=22, printed_page=22),
                                     'figure page among the panel pages and rendered'),
    'printed page off the pin': ('tm2315_fig04', _set_fig(printed_page=99),
                                 'figure printed page from the pin offset'),
    'url not the pin': ('tm2315_fig04', lambda d: d['source'].update(url='https://example.invalid/x.pdf'),
                        'source url pinned'),
    "url of the other report": ('tm2315_fig04', lambda d: d['source'].update(
        url=_printed_urls()['TM2318']), 'source url pinned'),
    'pending panel': ('tm2315_fig04', lambda d: d['panels'][0].update(pending='stopped for the owner'),
                      'panel main not pending'),
    'one hint fewer than ends': ('tm2315_fig10', lambda d: d['panels'][0]['bar_ends'][0]['hints'].pop(),
                                 'panel main bar ends v0_0_bars one end per hint, each of a stored point'),
    'end of point 6 of 6': ('tm2315_fig10',
                            lambda d: d['panels'][0]['bar_ends'][0]['ends'][0].update(point=6),
                            'panel main bar ends v0_0_bars one end per hint, each of a stored point'),
    'end of point -1': ('tm2315_fig10',
                        lambda d: d['panels'][0]['bar_ends'][0]['ends'][0].update(point=-1),
                        'panel main bar ends v0_0_bars one end per hint, each of a stored point'),
    'end of point True': ('tm2315_fig10',
                          lambda d: d['panels'][0]['bar_ends'][0]['ends'][0].update(point=True),
                          'panel main bar ends v0_0_bars one end per hint, each of a stored point'),
}


@pytest.mark.parametrize('name', sorted(STAGINGS))
def test_each_staging_fails_exactly_its_new_item(tmp_path, name):
    fid, edit, item = STAGINGS[name]
    _, fails = _dg1(tmp_path, fid, edit)
    assert fails == [('DG-1', item)]


def test_figure_page_not_rendered_fails_the_page_item(tmp_path):
    """Figure and panel on page 18 of TM2315, which is not a rendered page."""
    def edit(d):
        d['figure'].update(pdf_page=18, printed_page=18)
        d['panels'][0]['pdf_page'] = 18
    _, fails = _dg1(tmp_path, 'tm2315_fig04', edit)
    assert ('DG-1', 'figure page among the panel pages and rendered') in fails
    assert ('DG-1', 'figure printed page from the pin offset') not in fails


def test_a_figure_without_panels_fails_the_data_item(tmp_path):
    """The review's no-panels staging (P2 of probe_s4_09) passed every item at master."""
    _, fails = _dg1(tmp_path, 'tm2315_fig04', lambda d: d.update(panels=[]))
    assert ('DG-1', 'at least one panel with data') in fails
    assert ('DG-1', 'figure page among the panel pages and rendered') in fails


# =============================================================================
# V6: repeated and unplanned RC units
# =============================================================================
def _rc_unit_dir(d: Path, name: str, uid: str):
    u = d / name
    u.mkdir(parents=True)
    (u / 'manifest.json').write_text(json.dumps(dict(record='rc-model-unit', unit=dict(id=uid))))


def test_rc_loader_refuses_a_repeated_unit_id(tmp_path):
    d = tmp_path / 'runs'
    _rc_unit_dir(d, 'ker__P0__N4096', 'ker__P0__N4096')
    _rc_unit_dir(d, 'sys__N4096', 'sys__N4096')
    assert sorted(R._rc_load_runs(d)) == ['ker__P0__N4096', 'sys__N4096']
    _rc_unit_dir(d, 'retry-of-ker', 'ker__P0__N4096')        # another directory, the same id
    with pytest.raises(R.UsageError, match='appears twice'):
        R._rc_load_runs(d)


def test_rc_summary_exits_2_on_a_repeated_unit(tmp_path):
    base = tmp_path / '00runs'
    runs = TRC.synth_runs()
    TRC._write_runs(base / 'runs', runs, TRC.synth_driver())
    shutil.copytree(base / 'runs' / 'ker__P5__rT0p5__N4096', base / 'runs' / 'zz-copy')
    out = base / 'summary'
    assert R.main(['summary', '--runs', str(base / 'runs'), '--output-dir', str(out)]) == 2
    assert not out.exists()


def _with_unplanned(runs):
    src = runs['ker__P5__rT0p5__N4096']
    extra = copy.deepcopy(src)
    extra['meta']['unit'] = dict(src['meta']['unit'], id='ker__P5__rT0p5__N4096b')
    runs['ker__P5__rT0p5__N4096b'] = extra
    return runs


def test_vc9_fails_on_an_unplanned_unit():
    res = TRC.evaluate(_with_unplanned(TRC.synth_runs()))
    v9 = res['checks']['V-C9']
    assert v9['unplanned_units'] == ['ker__P5__rT0p5__N4096b']
    assert v9['missing_units'] == [] and v9['error_units'] == [] and v9['failures'] == []
    assert v9['passed'] is False and res['passed'] is False
    assert TRC.evaluate()['checks']['V-C9']['passed'] is True          # the planned set passes


# =============================================================================
# V7: --procs 0
# =============================================================================
class _Stop(Exception):
    pass


@pytest.fixture
def no_gw_env(monkeypatch):
    for k in ('NOISEDT_GW_OUT', 'NOISEDT_GW_WORKER_LABEL', 'NOISEDT_GW_PROCS'):
        monkeypatch.delenv(k, raising=False)


@pytest.mark.parametrize('cmd', ['model', 'closed-loop'])
@pytest.mark.parametrize('procs,reached', [('0', False), ('-1', False), ('1', True), ('3', True)])
def test_procs_zero_exits_2_before_the_output(tmp_path, monkeypatch, capsys, no_gw_env, cmd,
                                              procs, reached):
    seen = []

    def fake_out(path):
        seen.append(path)
        raise _Stop()
    monkeypatch.setattr(R, '_rc_out_dir', fake_out)
    out = tmp_path / '00runs' / 'o'
    code = R.main([cmd, '--cells', '16', '--host-label', 'owl',
                   '--procs', procs, '--output-dir', str(out)])
    assert code == 2 and not out.exists()
    assert bool(seen) is reached
    if not reached:
        assert '--procs must be >= 1' in capsys.readouterr().err


# =============================================================================
# V8, V9: actual_path and the summary's mesh_M
# =============================================================================
def test_closed_loop_on_a_copy_records_actual_path(tmp_path):
    cfg = tmp_path / 'cfg-copy.yaml'
    shutil.copyfile(CL_CFG, cfg)
    out = tmp_path / '00runs' / 'cl'
    env = _clean_env()
    env['NOISEDT_GW_THREADS'] = '1'
    for k in ('NOISEDT_GW_OUT', 'NOISEDT_GW_WORKER_LABEL', 'NOISEDT_GW_PROCS'):
        env.pop(k, None)
    p = subprocess.run([sys.executable, str(REPL_SCRIPT), 'closed-loop', '--cells', '16',
                        '--chunk', '0/130', '--host-label', 'owl', '--procs', '1',
                        '--config', str(cfg), '--output-dir', str(out)],
                       env=env, capture_output=True, text=True, cwd=str(ROOT), timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    want = dict(path='configs/void/msre_void_closed_loop.yaml', sha256=_sha(CL_CFG),
                actual_path=_own_tree_path(cfg))
    drv = json.loads((out / 'chunk-driver.json').read_text())
    assert drv['units'] == ['gp']
    assert drv['pins']['closed_loop_config'] == want
    unit = json.loads((out / 'gp' / 'manifest.json').read_text())
    # TASK-20261128-01 P2 (D1): the unit manifest holds the judged pins only; actual_path
    # lives in chunk-driver.json
    assert unit['pins']['closed_loop_config'] == {k: v for k, v in want.items()
                                                  if k != 'actual_path'}
    assert 'actual_path' not in json.dumps(unit)
    assert {k: v for k, v in unit['pins'].items() if k != 'closed_loop_config'} == \
        {k: v for k, v in TRD.PINS.items() if k != 'closed_loop_config'}


def _rd_eval(runs):
    return TRD.evaluate(runs)['checks']['completeness']


def _set_cl_pin(runs, fn):
    for i, (rid, r) in enumerate(sorted(runs.items())):
        fn(i, r['meta']['pins']['closed_loop_config'])
    return runs


def test_rd_completeness_judges_path_and_sha_not_actual_path():
    runs = _set_cl_pin(TRD.synth_runs(), lambda i, c: c.update(actual_path='00runs/a/copy.yaml'))
    assert _rd_eval(runs)['passed'] is True
    # units read from two different copies of the same config
    runs = _set_cl_pin(TRD.synth_runs(), lambda i, c: c.update(
        actual_path=f'<repo>/00runs/copy{i % 2}.yaml'))
    assert _rd_eval(runs)['passed'] is True
    # the judged parts stay judged
    runs = _set_cl_pin(TRD.synth_runs(), lambda i, c: c.update(actual_path='x', sha256='e' * 64))
    assert _rd_eval(runs)['passed'] is False
    runs = _set_cl_pin(TRD.synth_runs(), lambda i, c: c.update(actual_path='x', path='copy.yaml'))
    assert _rd_eval(runs)['passed'] is False
    runs = TRD.synth_runs()
    runs['d1']['meta']['pins']['closed_loop_config']['sha256'] = 'e' * 64
    assert _rd_eval(runs)['passed'] is False


def test_rd_summary_driver_block_carries_mesh_M(tmp_path):
    base = tmp_path / '00runs'
    rc = base / 'rc'
    rc.mkdir(parents=True)
    K = TRD.synth_K()
    np.savez(rc / 'result.npz', **TRD.synth_rc(K)['arrays'])
    (rc / 'manifest.json').write_text('{"record": "own"}\n')
    text = CL_CFG.read_text()
    old = yaml.safe_load(text)['rc_record']
    text = text.replace(old['result_sha256'], _sha(rc / 'result.npz'))
    text = text.replace(old['manifest_sha256'], _sha(rc / 'manifest.json'))
    cfg = tmp_path / 'closed_loop.yaml'
    cfg.write_text(text)
    runs = TRD.synth_runs(K)
    for r in runs.values():
        r['meta']['pins']['closed_loop_config'].update(sha256=_sha(cfg),
                                                       actual_path=_own_tree_path(cfg))
    TRD._write_runs(base / 'runs', runs, dict(TRD.synth_driver(), mesh_M=4096))
    out = base / 'summary'
    assert R.main(['closed-loop-summary', '--config', str(cfg), '--runs', str(base / 'runs'),
                   '--rc-record', str(rc), '--output-dir', str(out)]) == 0
    s = json.loads((out / 'summary.json').read_text())
    assert s['driver']['mesh_M'] == 4096
    assert s['checks']['completeness']['passed'] is True


# =============================================================================
# V10: a null R2 V_M1 in Q3, CP-J3 and CP-J5
# =============================================================================
def _rc_null_vm1(rt='1'):
    rc = TP.synthetic_rc()
    rc['R2']['V_M1_vol_pct'][rt] = None
    rc['R2']['words'] = 'unavailable'
    rc['R2']['factor'] = None
    return rc


@pytest.mark.parametrize('rt', TP.RTS)
def test_q3_stores_a_null_vm1_as_unavailable_with_its_reason(rt):
    rc = _rc_null_vm1(rt)
    for P in (TP.P_BOWL, 2 * TP.P_BOWL):
        q = TP.M.q3_at(rc, P)
        assert q['V_M1_vol_pct'][rt] == V_M1_UNAV
        f = float(P / TP.P_BOWL)
        for other in TP.RTS:
            if other != rt:
                assert q['V_M1_vol_pct'][other] == TP.VM1_SYN[other] * f
    assert TP.M.cpj3(rc, TP.M.q3_at(rc, TP.P_BOWL))['passed'] is True


@pytest.fixture(scope='module')
def null_vm1_result():
    trans = TP.M.load_transcription(TP.CONFIG)
    printed = TP.R.load_printed(TP.PRINTED)
    dig = TP.R.load_digitized(TP.DIGITIZED)
    rc = _rc_null_vm1('1')
    res = TP.M.compute(trans, rc, TP.synthetic_summaries(), printed, dig)
    return dict(res=res, n_rows=len(TP.R._printed_g(printed['cfg'], printed['items'])))


def test_cpj5_passes_a_null_vm1_with_its_reason(null_vm1_result):
    res = null_vm1_result['res']
    c5 = res['checks']['CP-J5']
    assert c5['passed'] is True and c5['missing'] == []
    assert res['checks']['CP-J3']['passed'] is True
    for tag, q in res['readings']['Q3'].items():
        assert q['V_M1_vol_pct']['1'] == V_M1_UNAV, tag
    assert TP.M.cpj5(res['readings'], null_vm1_result['n_rows'], 24)['passed'] is True


def test_cpj5_refuses_a_bare_null_vm1(null_vm1_result):
    for tag in ('P_bowl', 'Q1b'):
        rd = copy.deepcopy(null_vm1_result['res']['readings'])
        rd['Q3'][tag]['V_M1_vol_pct']['1'] = None
        c5 = TP.M.cpj5(rd, null_vm1_result['n_rows'], 24)
        assert c5['passed'] is False and c5['missing'] == [f'Q3 {tag} V_M1 1']
    rd = copy.deepcopy(null_vm1_result['res']['readings'])
    rd['Q3']['P_bowl']['V_M1_vol_pct']['1'] = dict(status='unavailable')        # no reason
    assert TP.M.cpj5(rd, null_vm1_result['n_rows'], 24)['passed'] is False
