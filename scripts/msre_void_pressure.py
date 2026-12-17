#!/usr/bin/env python3
"""Level (c) of the MSRE void replication, second reading: the pressure at the
voids in the core and the void from the measured modulus (card
TASK-20261121-04, phase P1).

The level (c) estimate of ``scripts/msre_void_replication.py`` (phase RC of
TASK-20261025-07) assumed the pump-bowl pressure, 19.696 psia (5 psig + 1
atm), at the voids. Its void is proportional to that pressure exactly
(``G_P = (a_V V/P0) K_rho``). This script reads the record of RC and two
P5c/P6c summaries, and computes, in pure Python (standard library, ``yaml``,
and the replication script loaded by path, unedited; no numpy, so no BLAS):

Q1  the pressure at the voids in the core from the design report ORNL-TM-728
    (transcription ``configs/void/msre_loop_pressures.yaml``, format
    ``msrnoise-msre-loop-pressures/1``): the lower bound Q1a = T3 + 1 atm,
    the upper bound Q1b = max(T2, T4) + 1 atm + (vessel height) rho/144, and
    the core estimate Q1c = T3 + 1 atm + (graphite height/2) rho/144 (psia;
    heights in ft, rho in lb/ft3; core friction and the upper-plenum head
    neglected, both raise it). rho is the fuel column named in the
    transcription (a labeled stand-in), with the smallest and the largest
    fuel column of Table 2.1 as a sensitivity.
Q2  the reports' P0 from T0/P0 = 40 (ORNL-TM-2318 p. 8, "in the range of 40"
    used as the point 40), T0 the mean of the reactor inlet and outlet
    temperatures: (i) Rankine and psia, (ii) kelvin and psia, (iii) kelvin
    and atm, (iv) Rankine and atm; each inside or outside the Q1 bracket.
    A non-absolute temperature scale is refused (not a reading).
Q3  level (c) at a pressure P: R2's V_M1 and every R5 rms times P/19.696, at
    Q1a, Q1c, Q1b, Q2(i), Q2(ii), with RC's words (``_bracket_word``,
    ``_pressure_word``) unchanged.
Q4  the void from the measured modulus at 5 MW: K_meas(f_n) =
    10^``_interp_log``(unflagged experimental symbols of ORNL-TM-2318 Fig.
    3a, f_n), f_n = 0.025 n cps, n = 1..6; V_A = 100 |G|_exp P/(a_V K_meas)
    (vol %), |G|_exp of ``_printed_g``, a_V = 0.18; V_A1 the mean of the
    four schemes at n = 1, at P = 19.696 psia, Q1c, Q1a, Q1b; the
    1/n^2-weighted pooled mean; m(r_T) = V_A1/V_M1(r_T) at 19.696 psia.
    Labeled assumptions: the Fig. 3a ordinate read as |K_rho| per unit
    dk/k; M-C1; a_V.
Q5  the 8 MW ratio g(omega_n) of model over measured, E2 Fig. 13 CABS, by
    linear interpolation of log10 g in log10 omega between the bracketing
    unambiguous points, omega_n = 2 pi f_n, for P5c r_T = 0, 0.5, 1 and the
    P6c plant unit; and V_M1(r_T) g(omega_1, r_T), "the 8 MW
    model-to-measurement ratio applied at 5 MW".

Pressure arithmetic is exact (``fractions.Fraction``; 1 atm = 14.696 psi);
Q3-Q5 are floats. Readings are reported, not judged. The judged checks say
only that the record is sound:

CP-J1 pins: the replication script, its printed and digitized inputs, the
      RC model config, the RC readings and the three summaries, and (with
      ``--sources-dir``) the three PDFs; a mismatch exits 2.
CP-J2 transcription: loader rules, T1-T11 complete, every string parses to
      its unit (a violation exits 2).
CP-J3 identity: Q3 at 19.696 psia equals R2's V_M1 and R5's rms bit for bit
      (a null R2 V_M1 is matched by Q3's unavailable entry).
CP-J4 wiring: Q4's formula with K = G_P_modulus x 19.696 x 100/(0.18 x
      0.064) reproduces R1's V_M of every entry within 1e-12 relative.
CP-J5 completeness: every planned item formed or unavailable with a reason
      (a null R2 V_M1 enters Q3 as unavailable, "R2 V_M1 unavailable").
CP-J6 no numpy, no BLAS: the manifest lists the loaded modules (without the
      site customizations; the full list is in ``chunk-driver.json``).

Usage::

    run --output-dir <fresh dir under 00runs/> (--host-label TEXT | --chunk 0/1)
        [--sources-dir DIR] [--config YAML] [--rc-summary DIR]
        [--p5c-summary FILE] [--p6c-summary FILE] [--p5-summary FILE]

``--chunk 0/1`` is the gateway's single unit (the host label then comes from
``NOISEDT_GW_WORKER_LABEL``, the output may be the gateway's empty
``{out}``). ``readings.json`` and ``manifest.json`` (written last) hold no
host, time or Python version, and every path they record is tree-relative
(the pinned files, the default record locations) or scrubbed (``<repo>``,
``<home>``), so two runs on two hosts compare file by file, bit for bit.
The manifest also lists the counted modules (below), a compared field: two
interpreters that load a different non-site module write different
manifests. The host fields, the input paths as given, and every loaded
module go into ``chunk-driver.json`` (written in both modes, before the
manifest): the gateway's driver record (``units`` ['readings'],
``unit_count`` 1, ``blas_kernel`` null since no BLAS is loaded), which the
gateway reads as the driver's record and never compares. CP-J6 counts the modules without the
site customizations (``sitecustomize``, ``usercustomize``), which only some
hosts load; it judges every loaded module.

Exit codes: 0 every CP-J passes; 1 one fails, with the record written; 2
invalid input (unknown or missing keys, a string that does not parse, a pin
that differs, an existing output directory) or any other error.

Nothing in this file is a host name, an account, a home path or a repository
URL.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import sys
import traceback
from fractions import Fraction
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parents[1]

SCHEMA = 'msrnoise.void.msre_pressure.p1'
TASK = 'TASK-20261121-04 P1'
FORMAT = 'msrnoise-msre-loop-pressures/1'
DEFAULT_CONFIG = 'configs/void/msre_loop_pressures.yaml'
REPLICATION_PATH = 'scripts/msre_void_replication.py'
REPLICATION_MODULE = 'msre_void_replication_cp'

ATM_PSI = Fraction('14.696')            # one atmosphere, psi (as in 19.696)
RANKINE_OFFSET = Fraction('459.67')     # deg R = deg F + 459.67
LB_FT3_PER_PSI_FT = Fraction(144)       # head psi = H_ft x rho/144
INCH_PER_FT = Fraction(12)
CPJ4_RTOL = 1.0e-12
HARMONICS = (1, 2, 3, 4, 5, 6)
RT_IDS = ('0', '0p5', '1')

# file pins (sha256): the replication script and its inputs, relative to the tree
TREE_PINS = {
    'replication_script': (REPLICATION_PATH,
                           '6e36afc9a73701691668c7a658676c9ebf6e71045868336ab47d5735a5a73ef9'),
    'printed': ('configs/void/msre_printed.yaml',
                '83434f733b093fcea24715ce027f3ec1c9f900a6f0f4978e3eda1f4422def109'),
    'digitized_tm2318_fig03a': ('configs/void/msre_digitized/tm2318_fig03a.yaml',
                                '99fb1cda40f791df51d868deff51103e9b8be4f06390d436cbb89f9ce6d756c0'),
    'model_config': ('configs/void/msre_void_model.yaml',
                     'e05d2a3b0720ac8cbdd95512b47b6690738182c69d863406d6d989e1c130436e'),
}
# record pins (sha256), default locations relative to the tree
RECORD_PINS = {
    'rc_readings': ('00runs/void/2026-11-13/rc-summary/readings.json',
                    'd96814564bcb3334678094941dc34445f504fd0e3b8c73025573357781f2cc71'),
    'p5c_summary': ('00runs/feedback/2026-11-09/p5c-summary-M4096/summary.json',
                    '0b418d853c3b48d6b6037618154c5fb403fed59cf4d5202737fa17f932237163'),
    'p6c_summary': ('00runs/feedback/2026-11-14/p6c-summary2-M4096/summary.json',
                    '3e1093b4f4d587e5bb6b42bbc68059e2dd918fd9f16b5670c39f94cf67e913d0'),
    'p5_summary': ('00runs/feedback/2026-11-18/atpower-p5-summary-M4096-r2/summary.json',
                   'd5af21d6f83b7d33e76157891af30d444fbaac1e45cddeeca7302ad79a71e19d'),
}
PDF_PINS = {
    'TM728': ('ORNL-TM-0728.pdf',
              '088d2e9f23a4f899f3bdca0635cd294dc73bb84d1438d187949e4a5bfff667cd'),
    'TM2315': ('ORNL-TM-2315.pdf',
               '44fb93dfc6d55fc486809da6ffd1b31863c64624fe0bc50d46f81060dd66d5f9'),
    'TM2318': ('ORNL-TM-2318.pdf',
               '8106b54c2dff5642e1397b06859b8c73d43486153af7d93dcdbfdd23b36bb779'),
}

# Q5 series: (summary, readings key, r_T id or None for the plant unit)
Q5_SERIES = (
    ('p5c_summary', 'm1__235U__P8__rT0__N4096', '0'),
    ('p5c_summary', 'm1__235U__P8__rT0p5__N4096', '0p5'),
    ('p5c_summary', 'm1__235U__P8__rT1__N4096', '1'),
    ('p6c_summary', 'p1__235U__P8__N4096', None),
)
Q5_ENTRY = 'e2_fig13/gain/cabs'

# ===========================================================================
# transcription (unknown and missing keys refused)
# ===========================================================================
TOP_KEYS = {'format', 'msrnoise_values_seen', 'sources', 'items', 'fuel_density_column'}
SOURCE_KEYS = {'file', 'sha256', 'url', 'citation'}
ITEM_KEYS = {'id', 'source', 'pdf_page', 'printed_page', 'locator', 'quote', 'values'}
VALUE_KEYS = {'key', 'printed', 'number', 'unit', 'qualifier'}
COLUMN_KEYS = {'column', 'basis', 'reason', 'context'}
CONTEXT_KEYS = {'source', 'pdf_page', 'printed_page', 'locator', 'quote', 'note'}
COLUMN_BASES = ('stand-in', 'printed locator')

# item id -> (source, PDF page, printed page, ((value key, unit), ...))
ITEMS = {
    'T1': ('TM728', 99, 66, (('base_cover_gas', 'psig'),)),
    'T2': ('TM728', 99, 66, (('reactor_inlet', 'psig'),)),
    'T3': ('TM728', 99, 66, (('reactor_outlet', 'psig'),)),
    'T4': ('TM728', 41, 9, (('distributor_inlet', 'psig'),)),
    'T5': ('TM728', 44, 12, (('reactor_top_outlet', 'psig'),)),
    'T6': ('TM728', 99, 66, (('hx_shell_inlet', 'psig'), ('hx_shell_outlet', 'psig'))),
    'T7': ('TM728', 172, 135, (('pump_head', 'ft'), ('pump_discharge', 'psig'),
                               ('pump_intake', 'psig'))),
    'T8': ('TM728', 41, 9, (('vessel_height', 'ft'), ('graphite_height', 'in.'))),
    'T9': ('TM728', 40, 8, (('thorium_uranium', 'lb/ft3'), ('highly_enriched', 'lb/ft3'),
                            ('partially_enriched', 'lb/ft3'), ('flush_coolant', 'lb/ft3'))),
    'T10': ('TM2318', 8, 8, (('t0_over_p0', 'units not printed'),)),
    'T11': ('TM728', 99, 66, (('reactor_inlet', 'degF'), ('reactor_outlet', 'degF'))),
}
FUEL_COLUMNS = ('thorium_uranium', 'highly_enriched', 'partially_enriched')
_NUM = r'(\d+(?:\.\d+)?)'
# printed forms by unit: the string must be one of these, with `number` the group
UNIT_FORMS = {
    'psig': (re.compile(rf'^{_NUM} psig$'), re.compile(rf'^~ ?{_NUM}$')),
    'degF': (re.compile(rf'^{_NUM}°F$'),),
    'ft': (re.compile(rf'^{_NUM}$'), re.compile(rf'^{_NUM}-ft-high$')),
    'in.': (re.compile(rf'^{_NUM}-in\.-high$'),),
    'lb/ft3': (re.compile(rf'^{_NUM}$'),),
    'units not printed': (re.compile(rf'^in the range of {_NUM}$'),),
}
QUALIFIERS = (None, '~', 'in the range of')


class UsageError(Exception):
    """Invalid input: exit 2."""


def _keys(obj, where: str, required: set) -> None:
    if not isinstance(obj, dict):
        raise UsageError(f'{where}: a mapping is required')
    missing = sorted(required - set(obj))
    unknown = sorted(set(obj) - required)
    if missing:
        raise UsageError(f'{where}: missing keys {missing}')
    if unknown:
        raise UsageError(f'{where}: unknown keys {unknown}')


def _text(v, where: str) -> str:
    if not isinstance(v, str) or not v.strip():
        raise UsageError(f'{where}: a nonempty string is required')
    return v


def _page(v, where: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise UsageError(f'{where}: a positive integer page is required')
    return v


def parse_value(v: dict, unit: str, where: str) -> Fraction:
    """The exact value of one transcribed value: ``printed`` must have a
    printed form of ``unit`` whose number is ``number``; the qualifier must
    match the form ('~' with a tilde, 'in the range of' with that phrase)."""
    _keys(v, where, VALUE_KEYS)
    printed = _text(v['printed'], f'{where}.printed')
    number = _text(v['number'], f'{where}.number')
    if v['unit'] != unit:
        raise UsageError(f'{where}.unit must be {unit!r}, got {v["unit"]!r}')
    if v['qualifier'] not in QUALIFIERS:
        raise UsageError(f'{where}.qualifier must be one of {QUALIFIERS}')
    if not re.fullmatch(_NUM, number):
        raise UsageError(f'{where}.number is not a decimal string: {number!r}')
    hit = None
    for form in UNIT_FORMS[unit]:
        m = form.match(printed)
        if m:
            hit = m
            break
    if hit is None:
        raise UsageError(f'{where}.printed {printed!r} is not a printed form of {unit!r}')
    if hit.group(1) != number:
        raise UsageError(f'{where}.number {number!r} differs from the printed number '
                         f'{hit.group(1)!r}')
    want = ('~' if printed.startswith('~') else
            'in the range of' if printed.startswith('in the range of') else None)
    if v['qualifier'] != want:
        raise UsageError(f'{where}.qualifier must be {want!r} for printed {printed!r}')
    return Fraction(number)


def load_transcription(path) -> dict:
    """The checked transcription: values (exact), its sha256 and path."""
    p = Path(path)
    if not p.is_absolute():
        p = (_REPO / p) if not p.exists() else p.resolve()
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise UsageError(f'config {path}: unreadable: {exc}') from exc
    try:
        cfg = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise UsageError(f'config {path}: not YAML: {exc}') from exc
    _keys(cfg, 'config', TOP_KEYS)
    if cfg['format'] != FORMAT:
        raise UsageError(f'config format must be {FORMAT!r}')
    if cfg['msrnoise_values_seen'] is not False:
        raise UsageError('config msrnoise_values_seen must be false')
    _keys(cfg['sources'], 'sources', set(PDF_PINS))
    for sid, (fname, sha) in PDF_PINS.items():
        src = cfg['sources'][sid]
        _keys(src, f'sources.{sid}', SOURCE_KEYS)
        for k in ('url', 'citation'):
            _text(src[k], f'sources.{sid}.{k}')
        if src['file'] != fname or src['sha256'] != sha:
            raise UsageError(f'sources.{sid}: file and sha256 must be {fname} {sha} (the pin)')
    items = cfg['items']
    if not isinstance(items, list):
        raise UsageError('items: a list is required')
    values, seen = {}, {}
    for i, it in enumerate(items):
        w = f'items[{i}]'
        _keys(it, w, ITEM_KEYS)
        iid = it['id']
        if iid not in ITEMS:
            raise UsageError(f'{w}: unknown item id {iid!r}')
        if iid in seen:
            raise UsageError(f'{w}: duplicate item id {iid!r}')
        sid, pdf, printed, spec = ITEMS[iid]
        if it['source'] != sid or _page(it['pdf_page'], f'{w}.pdf_page') != pdf or \
                _page(it['printed_page'], f'{w}.printed_page') != printed:
            raise UsageError(f'{w} ({iid}): source and pages must be {sid} PDF p. {pdf}, '
                             f'printed p. {printed}')
        _text(it['locator'], f'{w}.locator')
        quote = _text(it['quote'], f'{w}.quote')
        vals = it['values']
        if not isinstance(vals, list) or [v.get('key') if isinstance(v, dict) else None
                                          for v in vals] != [k for k, _ in spec]:
            raise UsageError(f'{w} ({iid}): values must be keys {[k for k, _ in spec]} in order')
        out = {}
        for j, (v, (key, unit)) in enumerate(zip(vals, spec)):
            out[key] = parse_value(v, unit, f'{w}.values[{j}]')
            if v['number'] not in quote:
                raise UsageError(f'{w}.values[{j}]: number {v["number"]!r} not in the quote')
        values[iid] = out
        seen[iid] = it
    missing = sorted(set(ITEMS) - set(seen), key=lambda s: int(s[1:]))
    if missing:
        raise UsageError(f'items: missing item ids {missing}')
    col = cfg['fuel_density_column']
    _keys(col, 'fuel_density_column', COLUMN_KEYS)
    if col['column'] not in FUEL_COLUMNS:
        raise UsageError(f'fuel_density_column.column must be one of {FUEL_COLUMNS}')
    if col['basis'] not in COLUMN_BASES:
        raise UsageError(f'fuel_density_column.basis must be one of {COLUMN_BASES}')
    _text(col['reason'], 'fuel_density_column.reason')
    ctx = col['context']
    _keys(ctx, 'fuel_density_column.context', CONTEXT_KEYS)
    if ctx['source'] not in PDF_PINS:
        raise UsageError('fuel_density_column.context.source must be a source id')
    _page(ctx['pdf_page'], 'fuel_density_column.context.pdf_page')
    _page(ctx['printed_page'], 'fuel_density_column.context.printed_page')
    for k in ('locator', 'quote', 'note'):
        _text(ctx[k], f'fuel_density_column.context.{k}')
    try:
        rel = p.resolve().relative_to(_REPO.resolve()).as_posix()
    except ValueError:
        rel = None
    return dict(cfg=cfg, values=values, items=seen, column=col,
                sha256=hashlib.sha256(raw).hexdigest(), path=rel or _scrub(str(p)))


# ===========================================================================
# small helpers
# ===========================================================================
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _scrub(text: str) -> str:
    out = text.replace(str(_REPO), '<repo>')
    home = os.environ.get('HOME')
    if home:
        out = out.replace(home, '<home>')
    return out


def _frac(x: Fraction) -> str:
    return f'{x.numerator}/{x.denominator}'


def _p(x: Fraction) -> dict:
    """An exact pressure (psia) with its float."""
    return dict(exact=_frac(x), psia=float(x))


def _unavailable(reason: str) -> dict:
    return dict(status='unavailable', reason=reason)


def _replication():
    """``scripts/msre_void_replication.py`` loaded by path (unedited)."""
    mod = sys.modules.get(REPLICATION_MODULE)
    if mod is not None:
        return mod
    path = _REPO / REPLICATION_PATH
    spec = importlib.util.spec_from_file_location(REPLICATION_MODULE, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[REPLICATION_MODULE] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(REPLICATION_MODULE, None)
        raise
    return mod


_HOSTLIKE_RE = re.compile(r'[A-Za-z][A-Za-z0-9-]*(?:\.[A-Za-z0-9-]+)+')
_IPV4_RE = re.compile(r'\b\d{1,3}(?:\.\d{1,3}){3}\b')
OWL_LABEL = 'owl'


def check_host_label(label, node: str | None = None) -> str:
    """A description of the host, never its name (as P5c's check)."""
    if label == OWL_LABEL:
        return label
    node = platform.node() if node is None else node
    if not isinstance(label, str) or not label.strip():
        raise UsageError('a run needs --host-label (a description of the host; never its '
                         'host name)')
    if '\n' in label or '\r' in label:
        raise UsageError('--host-label must be one line')
    names = {n for n in (node, node.split('.')[0]) if n}
    if any(n.lower() in label.lower() for n in names):
        raise UsageError('--host-label must not contain the host name')
    if '/' in label or '\\' in label or label.strip().startswith('~') or '@' in label:
        raise UsageError('--host-label must not be a path or user@host')
    if _HOSTLIKE_RE.search(label) or _IPV4_RE.search(label):
        raise UsageError('--host-label must not contain a host name or an address '
                         '(a dotted name or IPv4)')
    return label


# ===========================================================================
# pins (CP-J1)
# ===========================================================================
def _resolve(path, default_rel: str) -> Path:
    p = Path(path) if path is not None else _REPO / default_rel
    return p if p.is_absolute() else (Path.cwd() / p)


def check_pins(paths: dict, sources_dir) -> dict:
    """Every pinned file found and equal to its pin, or ``UsageError``."""
    out = {}
    for name, (rel, sha) in TREE_PINS.items():
        p = _REPO / rel
        if not p.is_file():
            raise UsageError(f'pinned input missing: {rel}')
        got = _sha256_file(p)
        if got != sha:
            raise UsageError(f'pinned input {rel} sha256 {got} != pin {sha}')
        out[name] = dict(path=rel, sha256=got)
    for name, (rel, sha) in RECORD_PINS.items():
        p = paths[name]
        if not p.is_file():
            raise UsageError(f'pinned record missing: {_scrub(str(p))}')
        got = _sha256_file(p)
        if got != sha:
            raise UsageError(f'pinned record {_scrub(str(p))} sha256 {got} != pin {sha}')
        out[name] = dict(default_path=rel, sha256=got)
    pdfs = {}
    for sid, (fname, sha) in PDF_PINS.items():
        rec = dict(file=fname, sha256_pinned=sha, checked=False, sha256_found=None)
        if sources_dir is not None:
            pdf = Path(sources_dir) / fname
            if not pdf.is_file():
                raise UsageError(f'source {sid} missing: {_scrub(str(pdf))}')
            got = _sha256_file(pdf)
            if got != sha:
                raise UsageError(f'source {sid} sha256 mismatch: {got} != pinned {sha}')
            rec.update(checked=True, sha256_found=got)
        pdfs[sid] = rec
    return dict(files=out, pdfs=pdfs)


# ===========================================================================
# Q1, Q2 (exact)
# ===========================================================================
def gauge_to_abs(psig: Fraction) -> Fraction:
    return psig + ATM_PSI


def head_psi(height_ft: Fraction, rho_lb_ft3: Fraction) -> Fraction:
    return height_ft * rho_lb_ft3 / LB_FT3_PER_PSI_FT


def q1_bounds(v: dict, rho: Fraction) -> dict:
    """Q1a, Q1b, Q1c (psia, exact) at salt density rho (lb/ft3)."""
    vessel_ft = v['T8']['vessel_height']
    graphite_ft = v['T8']['graphite_height'] / INCH_PER_FT
    p_lo = gauge_to_abs(v['T3']['reactor_outlet'])
    p_hi = gauge_to_abs(max(v['T2']['reactor_inlet'], v['T4']['distributor_inlet'])) + \
        head_psi(vessel_ft, rho)
    p_core = gauge_to_abs(v['T3']['reactor_outlet']) + head_psi(graphite_ft / 2, rho)
    return dict(Q1a=p_lo, Q1b=p_hi, Q1c=p_core)


Q2_CASES = (('i', 'R', 'psia'), ('ii', 'K', 'psia'), ('iii', 'K', 'atm'), ('iv', 'R', 'atm'))


def q2_pressure(t0_degf: Fraction, ratio: Fraction, temp_scale: str, pressure_unit: str
                ) -> Fraction:
    """P0 (psia) from T0/P0 = ratio, T0 on an absolute scale ('R' or 'K'),
    P0 in 'psia' or 'atm'. A non-absolute scale is not a reading (an
    ideal-gas ratio): refused."""
    if temp_scale == 'R':
        t = t0_degf + RANKINE_OFFSET
    elif temp_scale == 'K':
        t = (t0_degf + RANKINE_OFFSET) * Fraction(5, 9)
    else:
        raise UsageError(f'temperature scale {temp_scale!r} is not absolute: T0/P0 is an '
                         'ideal-gas ratio, so it is not a reading')
    if ratio <= 0:
        raise UsageError('T0/P0 must be positive')
    p = t / ratio
    if pressure_unit == 'psia':
        return p
    if pressure_unit == 'atm':
        return p * ATM_PSI
    raise UsageError(f'pressure unit {pressure_unit!r} is not psia or atm')


def q1_q2(v: dict, column: str) -> dict:
    rho = v['T9'][column]
    fuel = {c: v['T9'][c] for c in FUEL_COLUMNS}
    lo_c = min(fuel, key=lambda c: (fuel[c], c))
    hi_c = max(fuel, key=lambda c: (fuel[c], c))
    prim = q1_bounds(v, rho)
    sens = {tag: dict(column=c, rho_lb_ft3=_frac(fuel[c]),
                      **{k: _p(x) for k, x in q1_bounds(v, fuel[c]).items()})
            for tag, c in (('rho_min', lo_c), ('rho_max', hi_c))}
    t0 = (v['T11']['reactor_inlet'] + v['T11']['reactor_outlet']) / 2
    ratio = v['T10']['t0_over_p0']
    q2 = {}
    for tag, scale, unit in Q2_CASES:
        p = q2_pressure(t0, ratio, scale, unit)
        inside = prim['Q1a'] <= p <= prim['Q1b']
        q2[tag] = dict(temperature_scale=scale, pressure_unit=unit, **_p(p),
                       words='inside the Q1 bracket' if inside else 'outside the Q1 bracket')
    q1 = dict(
        rule=dict(Q1a='T3 + 1 atm (the lowest printed pressure on the vessel flow path)',
                  Q1b='max(T2, T4) + 1 atm + vessel height x rho/144 (inlet plus the whole '
                      'vessel head; friction only lowers the pressure along the flow)',
                  Q1c='T3 + 1 atm + (graphite height/2) x rho/144 (mean of a hydrostatic '
                      'profile over the graphite height above the outlet pressure; core '
                      'friction and the upper-plenum head neglected, both raise it)',
                  atm_psi=_frac(ATM_PSI)),
        conditions='design conditions, 10 MW, 1200 gpm ([728] p. 66); the 5 MW test had the '
                   'same flow and bowl pressure (labeled)',
        rho_column=column, rho_lb_ft3=_frac(rho),
        **{k: _p(x) for k, x in prim.items()},
        sensitivity=sens,
        T1_plus_atm_equals_rc_P0=(gauge_to_abs(v['T1']['base_cover_gas'])
                                  == Fraction(repr(_replication().RC_P0_PSIA))))
    q2_rec = dict(T0_degF=_frac(t0), ratio=_frac(ratio),
                  ratio_reading='"in the range of 40" used as the point 40 (RA rule 4)',
                  bracket_psia=[_p(prim['Q1a']), _p(prim['Q1b'])], cases=q2,
                  note='a non-absolute temperature scale is not a reading; none is preferred')
    return dict(q1=q1, q2=q2_rec, prim=prim, q2_exact={t: q2_pressure(t0, ratio, s, u)
                                                       for t, s, u in Q2_CASES})


# ===========================================================================
# Q3: level (c) at a pressure P
# ===========================================================================
def _rms_paths(r5: dict):
    """(path, rms, words) of every R5 rms entry, in a fixed order."""
    out = []
    for case in sorted(r5['by_case']):
        c = r5['by_case'][case]
        for lay in ('primary', 'secondary_pre_ruling'):
            if lay not in c:
                continue
            for alpha in sorted(c[lay]['alpha']):
                a = c[lay]['alpha'][alpha]
                for side in ('one_sided', 'two_sided'):
                    s = a[side]
                    out.append((f'{case}/{lay}/{alpha}/{side}', s.get('rms_psi'), s.get('words')))
    return out


V_M1_UNAVAILABLE = dict(status='unavailable', reason='R2 V_M1 unavailable')


def q3_at(rc: dict, P: Fraction) -> dict:
    R = _replication()
    f = float(P / Fraction(repr(R.RC_P0_PSIA)))
    vm1 = rc['R2']['V_M1_vol_pct']
    scaled = {rt: (None if vm1.get(rt) is None else vm1[rt] * f) for rt in RT_IDS}
    w = R._bracket_word([scaled[rt] for rt in RT_IDS])
    # a null R2 V_M1 is stored as unavailable with its reason (CP-J5)
    scaled = {rt: (dict(V_M1_UNAVAILABLE) if v is None else v) for rt, v in scaled.items()}
    rms = {}
    for path, val, _ in _rms_paths(rc['R5']):
        if val is None:
            rms[path] = _unavailable('R5 rms unavailable in the RC record')
            continue
        r = val * f
        rms[path] = dict(rms_psi=r, **R._pressure_word(r))
    return dict(P=_p(P), factor=f, V_M1_vol_pct=scaled, words=w['words'], x=w['x'], rms=rms)


# ===========================================================================
# Q4: the void from the measured modulus
# ===========================================================================
def void_from_modulus(g_exp: float, K: float, P: float, a_V: float) -> float:
    """V (vol %) = 100 |G|_exp P/(a_V K): Eq. (57) with G_P = (a_V V/P) K."""
    return 100.0 * g_exp * P / (a_V * K)


def k_from_gp(gp_modulus: float, P0: float, a_V: float, vf_ref_vol_pct: float) -> float:
    """K_rho of R1's own G_P at VF_ref: K = |G_P| P0 100/(a_V VF_ref)."""
    return gp_modulus * P0 * 100.0 / (a_V * vf_ref_vol_pct)


def k_meas(symbols: list, f: float):
    R = _replication()
    y = R._interp_log(symbols, f)
    return None if y is None else 10.0 ** y


def q4(rows: list, symbols: list, pressures: dict, vm1: dict) -> dict:
    R = _replication()
    a_V = R.RC_A_V
    kms = {}
    for n in HARMONICS:
        f = float(R.F0 * n)
        k = k_meas(symbols, f)
        kms[str(n)] = (dict(f_cps=f, K_meas=k) if k is not None else
                       dict(f_cps=f, **_unavailable('f_n not bracketed by unflagged symbols')))
    ents = []
    for scheme, ftxt, n, gtxt in rows:
        km = kms.get(str(n))
        e = dict(scheme=scheme, frequency_cps=ftxt, harmonic=n, G_exp=gtxt)
        if km is None or 'K_meas' not in km:
            e.update(_unavailable(f'K_meas unavailable at n = {n}'))
        else:
            e['V_A'] = {tag: void_from_modulus(R._fnum(gtxt), km['K_meas'], float(P), a_V)
                        for tag, P in pressures.items()}
        ents.append(e)
    by_p = {}
    for tag in pressures:
        n1 = [e for e in ents if e['harmonic'] == 1]
        if len(n1) != len(R.SCHEMES) or any('V_A' not in e for e in n1):
            v1 = None
        else:
            v1 = sum(e['V_A'][tag] for e in n1) / len(n1)
        av = [e for e in ents if 'V_A' in e]
        w = [1.0 / e['harmonic'] ** 2 for e in av]
        pooled = (sum(wi * e['V_A'][tag] for wi, e in zip(w, av)) / sum(w)) if av else None
        word = R._bracket_word([v1])
        by_p[tag] = dict(P=_p(pressures[tag]),
                         V_A1_vol_pct=v1 if v1 is not None else
                         _unavailable('a scheme at n = 1 is unavailable'),
                         words=word['words'], x=word['x'],
                         pooled_weighted_vol_pct=pooled if pooled is not None else
                         _unavailable('no entry available'),
                         pooled_unavailable=[f'{e["scheme"]} {e["frequency_cps"]}'
                                             for e in ents if 'V_A' not in e])
    v1b = by_p['P_bowl']['V_A1_vol_pct']
    m = {}
    for rt in RT_IDS:
        if isinstance(v1b, dict) or vm1.get(rt) is None:
            m[rt] = _unavailable('V_A1 or V_M1 unavailable')
        else:
            m[rt] = v1b / vm1[rt]
    return dict(
        formula='K_meas(f_n) = 10^interp(unflagged Fig. 3a symbols); V_A = 100 |G|_exp P/(a_V '
                'K_meas) (vol %); V_A1 the mean of the four schemes at n = 1; pooled with '
                'weights 1/n^2 (RC R4); m(r_T) = V_A1(19.696 psia)/V_M1(r_T)',
        a_V=a_V, assumptions=['the Fig. 3a ordinate is read as |K_rho| per unit dk/k (RB '
                              'finding 6, as R3)', 'M-C1 (G_P = (a_V V/P) K_rho)',
                              'a_V = 0.18 per unit void fraction (stand-in G4)'],
        n_symbols_unflagged=len(symbols), K_meas=kms, entries=ents, by_pressure=by_p,
        model_form_factor_m=m,
        note='the reading uses no model of the reactor dynamics; it is not a measurement of '
             'the void')


def cpj4(rc: dict, vf_ref: float) -> dict:
    """R1's V_M from R1's own G_P through Q4's formula (CP-J4)."""
    R = _replication()
    P0, a_V = R.RC_P0_PSIA, R.RC_A_V
    worst, n_ok, n_all, fails = 0.0, 0, 0, []
    if rc['R1'].get('VF_ref_vol_pct') != vf_ref:
        fails.append(f'R1 VF_ref {rc["R1"].get("VF_ref_vol_pct")!r} != printed {vf_ref!r}')
    for rt in RT_IDS:
        for e in rc['R1']['by_r_T'].get(rt, []):
            n_all += 1
            if e.get('V_M') is None or e.get('G_P_modulus') is None:
                fails.append(f'r_T {rt} {e.get("scheme")} {e.get("frequency_cps")}: no V_M')
                continue
            K = k_from_gp(e['G_P_modulus'], P0, a_V, vf_ref)
            v = void_from_modulus(R._fnum(e['G_exp']), K, P0, a_V)
            rel = abs(v - e['V_M']) / abs(e['V_M'])
            worst = max(worst, rel)
            if rel <= CPJ4_RTOL:
                n_ok += 1
            else:
                fails.append(f'r_T {rt} {e["scheme"]} {e["frequency_cps"]}: rel {rel:.3e}')
    return dict(passed=not fails and n_all > 0 and n_ok == n_all, n_entries=n_all, n_within=n_ok,
                worst_rel=worst, rtol=CPJ4_RTOL, failures=fails,
                rule='V = 100 |G|_exp P0/(a_V K), K = G_P_modulus x 19.696 x 100/(0.18 x 0.064), '
                     'against R1 V_M within 1e-12 relative')


# ===========================================================================
# Q5: the 8 MW ratio
# ===========================================================================
def q5_points(summary: dict, key: str) -> list:
    try:
        r1 = summary['readings'][key]['r1']
    except (KeyError, TypeError) as exc:
        raise UsageError(f'summary has no readings[{key!r}].r1') from exc
    ents = [e for e in r1 if e.get('key') == Q5_ENTRY]
    if len(ents) != 1:
        raise UsageError(f'readings[{key!r}].r1 has {len(ents)} entries {Q5_ENTRY!r}')
    pts = []
    for p in ents[0]['points']:
        if p.get('ambiguous') or p.get('excluded_v6') or p.get('log10_g') is None:
            continue
        pts.append(dict(x_value=float(p['omega']), y=float(p['log10_g'])))
    return pts


def q5(summaries: dict, vm1: dict) -> dict:
    R = _replication()
    series = {}
    for sname, key, rt in Q5_SERIES:
        pts = q5_points(summaries[sname], key)
        gs = {}
        for n in HARMONICS:
            om = 2.0 * math.pi * float(R.F0 * n)
            y = R._interp_log(pts, om)
            gs[str(n)] = (dict(omega=om, log10_g=y, g=10.0 ** y) if y is not None else
                          dict(omega=om, **_unavailable('omega_n not bracketed by unambiguous '
                                                        'points')))
        series[key] = dict(summary=sname, r_T=rt, n_points_unambiguous=len(pts), g=gs)
    applied = {}
    for sname, key, rt in Q5_SERIES:
        if rt is None:
            continue
        g1 = series[key]['g']['1']
        if 'g' not in g1 or vm1.get(rt) is None:
            applied[rt] = _unavailable('g(omega_1) or V_M1 unavailable')
        else:
            applied[rt] = vm1[rt] * g1['g']
    return dict(entry=Q5_ENTRY,
                rule='log10 g linear in log10 omega between the bracketing unambiguous points '
                     '(g = model/measured), omega_n = 2 pi 0.025 n rad/s',
                series=series, V_M1_times_g1_vol_pct=applied,
                applied_label='the 8 MW model-to-measurement ratio applied at 5 MW')


# ===========================================================================
# CP-J3, CP-J5, CP-J6
# ===========================================================================
def cpj3(rc: dict, q3_bowl: dict) -> dict:
    vm1 = rc['R2']['V_M1_vol_pct']
    fails = []
    if q3_bowl['factor'] != 1.0:
        fails.append(f'factor {q3_bowl["factor"]!r} != 1')
    for rt in RT_IDS:
        want = V_M1_UNAVAILABLE if vm1.get(rt) is None else vm1.get(rt)
        if q3_bowl['V_M1_vol_pct'][rt] != want:
            fails.append(f'V_M1 r_T {rt}')
    if q3_bowl['words'] != rc['R2']['words']:
        fails.append('R2 words')
    n = 0
    for path, val, words in _rms_paths(rc['R5']):
        n += 1
        got = q3_bowl['rms'][path]
        if val is None:
            continue
        if got.get('rms_psi') != val or got.get('words') != words:
            fails.append(f'R5 {path}')
    return dict(passed=not fails and n > 0, n_rms=n, failures=fails,
                rule='Q3 at 19.696 psia equals R2 V_M1 and R5 rms (and their words) bit for bit')


def _is_formed(x) -> bool:
    if isinstance(x, dict) and x.get('status') == 'unavailable':
        return isinstance(x.get('reason'), str) and bool(x['reason'])
    return isinstance(x, float) and math.isfinite(x)


def cpj5(readings: dict, n_rows: int, n_rms: int) -> dict:
    missing = []

    def need(cond, what):
        if not cond:
            missing.append(what)

    q1 = readings['Q1']
    for k in ('Q1a', 'Q1b', 'Q1c'):
        need(_is_formed(q1[k]['psia']), f'Q1 {k}')
        for s in ('rho_min', 'rho_max'):
            need(_is_formed(q1['sensitivity'][s][k]['psia']), f'Q1 {s} {k}')
    for tag, _, _ in Q2_CASES:
        c = readings['Q2']['cases'].get(tag)
        need(c is not None and _is_formed(c['psia']) and c['words'] in (
            'inside the Q1 bracket', 'outside the Q1 bracket'), f'Q2 {tag}')
    for tag in Q3_PRESSURES:
        q = readings['Q3'].get(tag)
        need(q is not None, f'Q3 {tag}')
        if q is None:
            continue
        for rt in RT_IDS:
            need(_is_formed(q['V_M1_vol_pct'][rt]), f'Q3 {tag} V_M1 {rt}')
        need(len(q['rms']) == n_rms, f'Q3 {tag} rms count')
        for path, r in q['rms'].items():
            need(_is_formed(r.get('rms_psi', r)), f'Q3 {tag} rms {path}')
    q = readings['Q4']
    need(sorted(q['K_meas']) == [str(n) for n in HARMONICS], 'Q4 harmonics')
    for n, km in q['K_meas'].items():
        need(_is_formed(km.get('K_meas', km)), f'Q4 K_meas n {n}')
    need(len(q['entries']) == n_rows, 'Q4 entry count')
    for e in q['entries']:
        if 'V_A' in e:
            need(sorted(e['V_A']) == sorted(Q4_PRESSURES), f'Q4 {e["scheme"]} {e["frequency_cps"]}')
            for v in e['V_A'].values():
                need(_is_formed(v), f'Q4 {e["scheme"]} {e["frequency_cps"]}')
        else:
            need(_is_formed(e), f'Q4 {e["scheme"]} {e["frequency_cps"]}')
    need(sorted(q['by_pressure']) == sorted(Q4_PRESSURES), 'Q4 pressures')
    for tag, b in q['by_pressure'].items():
        need(_is_formed(b['V_A1_vol_pct']), f'Q4 V_A1 {tag}')
        need(_is_formed(b['pooled_weighted_vol_pct']), f'Q4 pooled {tag}')
    for rt in RT_IDS:
        need(_is_formed(q['model_form_factor_m'][rt]), f'Q4 m {rt}')
    q = readings['Q5']
    for _, key, rt in Q5_SERIES:
        s = q['series'].get(key)
        need(s is not None and sorted(s['g']) == [str(n) for n in HARMONICS], f'Q5 {key}')
        if s is None:
            continue
        for n, g in s['g'].items():
            need(_is_formed(g.get('g', g)), f'Q5 {key} n {n}')
        if rt is not None:
            need(_is_formed(q['V_M1_times_g1_vol_pct'][rt]), f'Q5 applied {rt}')
    return dict(passed=not missing, missing=missing,
                rule='every planned item formed (finite) or unavailable with a reason; harmonics '
                     'n = 1..6 present in Q4 and Q5')


_BLAS_HINTS = ('numpy', 'scipy', 'openblas', 'mkl', 'blis', 'msrnoise')
# the interpreter's site customizations: loaded by `site` on some hosts only (owl's
# system sitecustomize, none on a worker), so they are left out of the module count
SITE_CUSTOMIZE_MODULES = ('sitecustomize', 'usercustomize')


def counted_modules(modules: list) -> list:
    """The loaded modules without the site customizations (and their submodules)."""
    return [m for m in modules if m.split('.')[0] not in SITE_CUSTOMIZE_MODULES]


def cpj6(modules: list) -> dict:
    """Judged on every loaded module; counted without the site customizations."""
    hits = sorted(m for m in modules
                  if any(m == h or m.startswith(h + '.') or m.startswith('_' + h)
                         for h in _BLAS_HINTS))
    return dict(passed='numpy' not in modules and not hits, numpy_loaded='numpy' in modules,
                flagged_modules=hits, n_modules=len(counted_modules(modules)),
                count_excludes=list(SITE_CUSTOMIZE_MODULES),
                rule="'numpy' absent from sys.modules, and no module of numpy, scipy, msrnoise "
                     'or a BLAS library')


# ===========================================================================
# the run
# ===========================================================================
Q3_PRESSURES = ('P_bowl', 'Q1a', 'Q1c', 'Q1b', 'Q2_i', 'Q2_ii')
Q4_PRESSURES = ('P_bowl', 'Q1c', 'Q1a', 'Q1b')


def _load_json(path: Path, what: str) -> dict:
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise UsageError(f'{what}: unreadable JSON: {exc}') from exc


def compute(trans: dict, rc: dict, summaries: dict, printed: dict, dig: dict) -> dict:
    """Q1-Q5 and CP-J2..CP-J5 from loaded inputs (no I/O)."""
    R = _replication()
    v = trans['values']
    qq = q1_q2(v, trans['column']['column'])
    prim, q2x = qq['prim'], qq['q2_exact']
    p_bowl = Fraction(repr(R.RC_P0_PSIA))
    q3_p = dict(P_bowl=p_bowl, Q1a=prim['Q1a'], Q1c=prim['Q1c'], Q1b=prim['Q1b'],
                Q2_i=q2x['i'], Q2_ii=q2x['ii'])
    q3 = {tag: q3_at(rc, P) for tag, P in q3_p.items()}
    vm1 = rc['R2']['V_M1_vol_pct']
    rows = R._printed_g(printed['cfg'], printed['items'])
    panel = R._panel(dig, 'tm2318_fig03a')
    symbols = R._pts(R._set(panel, 'experimental'), only_unflagged=True)
    q4_p = dict(P_bowl=p_bowl, Q1c=prim['Q1c'], Q1a=prim['Q1a'], Q1b=prim['Q1b'])
    q4r = q4(rows, symbols, q4_p, vm1)
    q5r = q5(summaries, vm1)
    vf_ref = R._fnum(R._val(printed['items'], 'tm2318_p40_vf_ref'))
    readings = dict(Q1=qq['q1'], Q2=qq['q2'], Q3=q3, Q4=q4r, Q5=q5r)
    n_rms = len(_rms_paths(rc['R5']))
    checks = {
        'CP-J2': dict(passed=True, n_items=len(trans['items']),
                      n_values=sum(len(x) for x in v.values()),
                      rule='loader rules; T1-T11 complete; every string parses to its unit '
                           '(a violation exits 2)'),
        'CP-J3': cpj3(rc, q3['P_bowl']),
        'CP-J4': cpj4(rc, vf_ref),
        'CP-J5': cpj5(readings, len(rows), n_rms),
    }
    return dict(readings=readings, checks=checks)


def _out_dir(path) -> Path:
    """Fresh under 00runs/, or the gateway's {out} (NOISEDT_GW_OUT; may exist if empty)."""
    p = Path(path).resolve()
    gw = os.environ.get('NOISEDT_GW_OUT')
    if gw and Path(gw).resolve() == p:
        if p.exists() and any(p.iterdir()):
            raise UsageError('the gateway output directory is not empty')
        return p
    if '00runs' not in p.parts:
        raise UsageError(f'--output-dir must lie under a 00runs/ directory: {_scrub(str(p))}')
    if p.exists():
        raise UsageError(f'--output-dir exists (outputs are append-only): {_scrub(str(p))}')
    return p


DRIVER_FILE = 'chunk-driver.json'      # the gateway's driver record, never an output
DRIVER_RECORD = 'msre-void-pressure-driver'
UNITS = ('readings',)                   # one unit: the run is one chunk (--chunk 0/1)


def _now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def run_command(args) -> int:
    started = _now()
    if args.chunk is not None:
        if args.chunk != '0/1':
            raise UsageError(f'--chunk must be 0/1 (one unit), got {args.chunk!r}')
        label = os.environ.get('NOISEDT_GW_WORKER_LABEL')
        if args.host_label is not None:
            raise UsageError('--chunk takes the host label from NOISEDT_GW_WORKER_LABEL, '
                             'not --host-label')
        if not label:
            raise UsageError('--chunk 0/1 needs NOISEDT_GW_WORKER_LABEL (a gateway job)')
    else:
        label = args.host_label
    label = check_host_label(label)
    out = _out_dir(args.output_dir)
    paths = dict(rc_readings=(_resolve(args.rc_summary, str(Path(RECORD_PINS['rc_readings'][0])
                                                            .parent)) / 'readings.json'),
                 p5c_summary=_resolve(args.p5c_summary, RECORD_PINS['p5c_summary'][0]),
                 p6c_summary=_resolve(args.p6c_summary, RECORD_PINS['p6c_summary'][0]),
                 p5_summary=_resolve(args.p5_summary, RECORD_PINS['p5_summary'][0]))
    pins = check_pins(paths, args.sources_dir)
    trans = load_transcription(args.config)
    R = _replication()
    try:
        printed = R.load_printed(_REPO / TREE_PINS['printed'][0])
        dig = R.load_digitized(_REPO / 'configs/void/msre_digitized')
    except R.UsageError as exc:
        raise UsageError(str(exc)) from exc
    rc_doc = _load_json(paths['rc_readings'], 'RC readings')
    if rc_doc.get('schema') != 'msrnoise.void.msre_replication.rc':
        raise UsageError('RC readings: schema must be msrnoise.void.msre_replication.rc')
    rc = rc_doc['readings']
    summaries = {k: _load_json(paths[k], k) for k in ('p5c_summary', 'p6c_summary')}
    res = compute(trans, rc, summaries, printed, dig)
    modules = sorted(sys.modules)
    res['checks']['CP-J1'] = dict(passed=True, files=pins['files'], pdfs=pins['pdfs'],
                                  rule='every pinned input equals its sha256 (a mismatch exits '
                                       '2); the PDFs with --sources-dir')
    res['checks']['CP-J6'] = cpj6(modules)
    checks = {k: res['checks'][k] for k in sorted(res['checks'])}
    passed = all(c['passed'] for c in checks.values())
    body = dict(schema=SCHEMA, task=TASK,
                transcription=dict(path=trans['path'], sha256=trans['sha256'],
                                   format=FORMAT, fuel_density_column=trans['column']),
                pins={k: v['sha256'] for k, v in pins['files'].items()},
                readings=res['readings'], checks=checks, passed=passed)
    raw = (json.dumps(body, indent=1, sort_keys=True, ensure_ascii=False) + '\n').encode()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'readings.json').write_bytes(raw)
    ident = R.tree_identity()
    script = Path(__file__).resolve()
    raw_sha = hashlib.sha256(raw).hexdigest()
    code = 0 if passed else 1
    # Host-dependent fields (host label, times, input paths, Python version, the full list of
    # loaded modules, the BLAS core variable) go into the driver record only: the gateway reads
    # it as the driver's record, not an output, so the overlap compares readings.json and
    # manifest.json bit for bit without them (helpers/noisedt_gw/README.md, P2b.1, P2b.4).
    # manifest.json does carry the counted module list (sys.modules without the site
    # customizations), so that list is a compared field: two interpreters that load a
    # different non-site module write different manifests and the overlap fails, loudly
    # (REV-4f650f6-02).
    site = sorted(set(modules) - set(counted_modules(modules)))
    driver = dict(
        record=DRIVER_RECORD, schema=SCHEMA, task=TASK, subcommand='run',
        units=list(UNITS), unit_count=len(UNITS), chunk=args.chunk, host_label=label,
        blas_kernel=None,
        blas_kernel_note='the script loads no BLAS (CP-J6); the kernel of the environment is '
                         "the gateway's probe",
        openblas_coretype=os.environ.get('OPENBLAS_CORETYPE'),
        python=platform.python_version(), modules_loaded=modules,
        site_customizations_loaded=site,
        inputs={k: dict(path=_scrub(str(p)), sha256=pins['files'][k]['sha256'])
                for k, p in paths.items()},
        sources_dir=None if args.sources_dir is None else _scrub(str(Path(args.sources_dir)
                                                                     .resolve())),
        commit=ident['commit'], tree=ident['tree'], tree_dirty=ident['dirty'],
        artifacts={'readings.json': raw_sha}, passed=passed, exit_code=code,
        started_utc=started, finished_utc=_now())
    (out / DRIVER_FILE).write_text(json.dumps(driver, indent=1, sort_keys=True,
                                              ensure_ascii=False) + '\n')
    manifest = dict(
        schema=SCHEMA, task=TASK, subcommand='run',
        chunk=args.chunk, commit=ident['commit'], tree=ident['tree'], dirty=ident['dirty'],
        dirty_paths=ident['dirty_paths'],
        script=dict(path=_scrub(str(script)), sha256=_sha256_file(script)),
        transcription=dict(path=trans['path'], sha256=trans['sha256']),
        inputs={k: dict(sha256=pins['files'][k]['sha256']) for k in paths},
        sources=pins['pdfs'], modules=counted_modules(modules),
        modules_rule='sorted sys.modules without the site customizations '
                     f'{list(SITE_CUSTOMIZE_MODULES)}; the full list is in {DRIVER_FILE}',
        provenance=DRIVER_FILE,
        checks={k: c['passed'] for k, c in checks.items()}, passed=passed,
        msrnoise_model_values_seen=True,
        artifacts={'readings.json': raw_sha})
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, sort_keys=True,
                                                  ensure_ascii=False) + '\n')
    for k, c in checks.items():
        print(f'{k}: {"pass" if c["passed"] else "FAIL"}')
    print(f'record: {_scrub(str(out))}')
    return code


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog='msre_void_pressure.py',
        description='Level (c) of the MSRE void replication at the core pressure and the void '
                    'from the measured modulus (card TASK-20261121-04 P1; pure Python, no '
                    'numpy). Exit 0 every CP-J passes, 1 one fails (record written), 2 invalid '
                    'input, a pin mismatch, or any other error.')
    sub = parser.add_subparsers(dest='command', required=True)
    rn = sub.add_parser('run', help='readings Q1-Q5 and checks CP-J1..CP-J6')
    rn.add_argument('--output-dir', required=True,
                    help="fresh directory under 00runs/ (or the gateway's empty {out})")
    who = rn.add_mutually_exclusive_group(required=True)
    who.add_argument('--host-label', default=None,
                     help="a description of the host, never its name (the literal 'owl' "
                          'accepted)')
    who.add_argument('--chunk', default=None,
                     help='0/1: the single gateway unit (label from NOISEDT_GW_WORKER_LABEL)')
    rn.add_argument('--sources-dir', default=None,
                    help='directory holding ORNL-TM-0728.pdf, ORNL-TM-2315.pdf and '
                         'ORNL-TM-2318.pdf: their sha256 is checked against the pins')
    rn.add_argument('--config', default=DEFAULT_CONFIG,
                    help=f'the transcription (default {DEFAULT_CONFIG})')
    rn.add_argument('--rc-summary', default=None,
                    help='the RC summary directory holding readings.json (default <tree>/'
                         f'{Path(RECORD_PINS["rc_readings"][0]).parent}; sha256 pinned)')
    rn.add_argument('--p5c-summary', default=None,
                    help=f'P5c summary.json (default <tree>/{RECORD_PINS["p5c_summary"][0]}; '
                         'sha256 pinned)')
    rn.add_argument('--p6c-summary', default=None,
                    help=f'P6c summary.json (default <tree>/{RECORD_PINS["p6c_summary"][0]}; '
                         'sha256 pinned)')
    rn.add_argument('--p5-summary', default=None,
                    help=f'P5 summary.json (default <tree>/{RECORD_PINS["p5_summary"][0]}; '
                         'sha256 pinned, recorded only)')
    args = parser.parse_args(argv)
    try:
        return run_command(args)
    except UsageError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    except Exception:
        traceback.print_exc()
        return 2


if __name__ == '__main__':
    sys.exit(main())
