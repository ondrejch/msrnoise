#!/usr/bin/env python3
"""Replication of the MSRE void-fraction measurement from neutron noise
(card TASK-20261025-07, addendum of 2026-11-12, phase RA: level (a)).

Level (a) checks whether the printed results of ORNL-TM-2318 (Robinson and
Fry, 1969) and ORNL-TM-2315 (Fry, Kryter, Robinson, 1968) follow from their
own printed inputs. It uses only the transcription
``configs/void/msre_printed.yaml`` (format ``msrnoise-msre-void-printed/1``)
and exact rational arithmetic; it computes no msrnoise model value.

Subcommands
===========
``arithmetic``
    Reads the transcription, writes the readings A1-A8 and the fixed
    headline into ``readings.json`` of a fresh ``--output-dir`` (under a
    ``00runs/`` directory), then ``manifest.json`` (the completion marker:
    config sha256, both PDF pins, commit, script sha256,
    ``msrnoise_model_values_seen: false``). With ``--sources-dir DIR`` the
    sha256 of both PDFs in DIR is checked against the pins first.
``refit`` (phase RB, level (b))
    Reads the seven digitized figures ``configs/void/msre_digitized/``
    (format ``msrnoise-msre-void-digitized/1``, written by
    ``scripts/msre_void_digitize.py``; each must carry
    ``msrnoise_values_seen: false``) and the transcription, and writes the
    readings B1-B8 of card section G into ``readings.json`` and then
    ``manifest.json`` (config and digitized sha256, PDF pins, commit, script
    sha256, ``msrnoise_model_values_seen: false``). B1 the Fig. 10 curve
    nodes against the printed fits; B2 alpha by three estimators with a
    first-order reading uncertainty; B3 the two-parameter fit; B4 its
    identifiability (seed 2026111202, 10,000 draws); B5 NPSD-bar of the Fig. 8
    spectra (bins centered on k d, owner ruling 2026-11-13; unavailable while
    a bin of 4..17 is ambiguous or unread, with the all-stored-bins value
    beside) next to Fig. 7 and Fig. 10; B6 the [2315] Fig. 4 ratio and fall;
    B7 the [2318] chain at 0.025 cps; B8 [2318] Fig. 9; F11 the [2318] Fig. 11
    value points against Tables 1-3, the two dots excluded by the owner
    ruling shown apart. Readings built on flagged values are given twice: all
    values, and unflagged only. An undefined reading (a non-positive b in B3
    or denominator in B2, a zero R_min) is null with a ``reason``;
    ``readings.json`` is strict JSON (a NaN or an infinity left in it exits
    2, nothing written). No exit 1.
``model`` (phase RC, level (c); farmable: ``--chunk i/N``)
    The msrnoise estimate (card section H). Reads
    ``configs/void/msre_void_model.yaml`` (format
    ``msrnoise-msre-void-model/1``; every setting must equal the card's) and
    runs the P5c model of ``scripts/msre_feedback_compare.py`` (loaded by
    path, unedited; ``configs/feedback/msre_235u.yaml``) on one frequency
    grid: F1 = 0.025 n cps (n = 1..6), F2 = the [2315] Fig. 8 bin centers
    k d (k = 4..17, d = 15/128 cps; owner ruling of 2026-11-13), F2L =
    (k + 1/2) d (the pre-ruling layout, a labeled secondary), F5 = k d
    (k = 1..3), F3 = 0.2..4 cps, F4 = the [2318] Fig. 3a curve nodes and
    symbol abscissas. 13 units: per mesh 4096 and 2048 the system (V-C2,
    V-C3) and the kernels at 0 MW and at 5 MW with r_T = 0, 0.5, 1
    (absorption input, K_rho = power/rho_A, V-C4); at 4096 the zero-power
    FV response against ``flowing.harmonic_reference_cell_averages`` (V-C6,
    as P5c's run_v6) and the R7 sensitivities (fission input; E3
    coefficients). Each unit writes ``<unit>/result.npz`` (numeric,
    uncompressed) then ``<unit>/manifest.json`` (deterministic: pins, commit,
    tree, no time, host or computed float), so a rerun on another host
    compares file by file; the host label, environment, kernel, times, ENDF
    h5 status and the reference's refusal messages go into
    ``chunk-driver.json``. ``--procs`` processes (default
    ``NOISEDT_GW_PROCS`` or 1; ``--procs 0`` exits 2), each with the six
    thread variables at ``NOISEDT_GW_THREADS`` or 1, set before numpy is
    imported.
``summary`` (phase RC)
    Judges V-C1..V-C9 on a model run (``--runs``, with its driver record:
    ``chunk-driver.json`` or the gateway's ``chunk-manifest.json``) and
    writes ``summary.json``, ``readings.json`` (R1-R7 with their fixed
    words) and last ``manifest.json``. M-C1 enters through
    ``void_noise.void_continuum`` and ``continuum_csd`` with the transfer
    row h_inf = -a_V K_rho, a_V = 0.18 per unit void fraction (the quoted
    -0.18 % dk/k per vol %, stand-in G4), P0 = 19.696 psia (stand-in G5):
    G_P(omega; V) = (a_V V/P0) K_rho in psi^-1. A frequency that the
    reference refuses, or that fails V-C6 below 1e-2 rad/s, is unavailable
    in every reading, never substituted. With ``--overlap-runs`` it also
    requires every K_rho within 1e-9 relative and every word of R1-R7
    identical on the rerun. A unit id found twice in a run directory exits 2;
    V-C9 fails on a missing, an unplanned or an errored unit.
``closed-loop`` (phase RD, level (d); farmable: ``--chunk i/N``)
    The closed loop (card section I). Reads
    ``configs/void/msre_void_closed_loop.yaml`` (format
    ``msrnoise-msre-void-closed-loop/1``; every setting must equal the
    card's). G_P of RC (P5c ``run_ker`` at 4096 cells, 5 MW, r_T 0.5,
    absorption input; M-C1 at the truth alpha0 = 4.5e-4) at the 127
    harmonics of f0 = 0.025 cps; records of N = 2^15 samples at 6.4 Hz: the
    band-limited sawtooth p(t) = -(a/pi) sum_n sin(2 pi n f0 t)/n (a = 0.3
    psi, n = 1..127, harmonic n on FFT bin 128 n) and the flux sum_n
    Re[G_P(omega_n) c_n e^(i omega_n t)], c_n = i a/(pi n), plus a
    background of two independent flat channels
    (``synthesis.synthesize_csd``, factor cholesky, band 0.005-3.0 Hz,
    S_n = 1e-6 psi^2/Hz, S_b = |G_P(omega_1)|^2 a^2/(2 pi^2)/(SNR x 0.0125
    cps)). Units (130): ``gp`` (K_rho, G_P), ``d1`` (no background), and 64
    replicates at SNR 10 (SeedSequence(2026111201)) and at SNR 1
    (SeedSequence(2026111203)), replicate r from ``.spawn(64)[r].spawn(2)``
    (test record background, no-test record). Estimators at n = 1..6: E1
    the flux line power of the test record minus the no-test record's over
    the pressure line power (L = 2|X_k|^2/N^2, bin 128 n); E2
    S_hat[N, P]/S_hat[P, P] at Welch bin 8 n (``welch_csd``, nperseg 2048)
    with the squared coherence; E3 X_N/X_P at bin 128 n. Unit outputs and
    the driver record as ``model``. RD2: ``--replicates R`` (default 64)
    and ``--first-replicate R0`` (default 0) give 2 + 2R units, replicate r
    in [R0, R0 + R) from ``SeedSequence(e).spawn(R0 + R)[r].spawn(2)``
    (entropies and ids ``r{r:02d}`` unchanged; for r < 64 the same streams
    as at R = 64); admitted (R, R0) are (64, 0) and (1024, 0) (OQ-G1 (a)),
    any other exits 2. The driver record names ``replicates`` and
    ``first_replicate``.
``closed-loop-summary`` (phase RD)
    Judges completeness (130 units, one commit, pins, seed spawn keys, the
    driver record), rc_identity (K_rho at n = 1..6 against RC's record
    ``ker__P5__rT0p5__N4096`` within 1e-9 relative per element), D1 (no
    background: harmonic powers within 1e-12 of a^2/(2 pi^2 n^2), E2 and
    E3 equal G_P and E1 equals |G_P|^2 within 1e-10, Eq. (57) at VF_ref =
    0.064 vol % returns alpha0 within 1e-10) and D2 (SNR 10, n = 1: the five
    t of Re, Im of G_E2 - G_P and G_E3 - G_P and of E1's line-power
    difference minus the signal line power, max |t| <= 2.648467); writes
    D3 (per study, estimator and harmonic: the inferred void over alpha0,
    the modulus bias, the coherence, the share of negative E1 differences;
    the Table 5 spread beside). With ``--overlap-runs`` each unit's three
    estimates must agree within 1e-9 relative, the five t within 1e-6, and
    every verdict. The driver pins of ``closed-loop`` name the config of
    record (``path``) and the file read (``actual_path``, tree-relative or
    scrubbed); unit manifests carry ``path`` and the sha256 only (earlier
    units also ``actual_path``, not judged); only ``path`` and the sha256 are
    judged. Driver records name ``blas_kernel`` (the probed OpenBLAS core) and
    ``blas_kernel_asked`` (``OPENBLAS_CORETYPE`` or ``'native'``). ``summary.json``'s
    driver block carries ``mesh_M``. RD2: the same ``--replicates`` and
    ``--first-replicate`` (completeness over 2 + 2R units, D2's bound from
    the table {64: 2.648467, 1024: 2.573542}, Sidak df R - 1; at R != 64 a
    readings block ``subset_r64``, D3 and ``d2_t`` over r < 64);
    ``--chunk-records FILE...`` (excludes ``--driver-record``; chunks i/N
    each once, one commit, tree, probed kernel and ``h8``, units disjoint
    with the plan as their union, else exit 2); ``--overlap-chunk i/N`` with
    ``--overlap-runs`` holding that chunk only (with ``--chunk-records`` N
    their chunk count, else exit 2; each unit within 1e-9
    relative, the five t with the overlap's units substituted within 1e-6,
    every verdict identical); at every R ``readings_scatter.json`` (the
    per-replicate sd/mean of V/alpha0 over n = 1..3, 1..4, 1..5, ddof 1,
    its median; E2, and E1 over the replicates nonnegative at the
    harmonics used, with drop counts). The default ``summary.json`` and
    ``readings.json`` are unchanged.

Interval rule (card F, fixed): a printed decimal string whose last printed
digit has unit ``q`` stands for the closed interval ``[s - q/2, s + q/2]``
("0.00121": q = 1e-5; "5.0 x 10^-3": q = 1e-4; an integer: q = 1).
Products and quotients of positive intervals go by their endpoints in
``fractions.Fraction``; a difference is ``[a_lo - b_hi, a_hi - b_lo]``; a
square root is compared by squaring the printed interval. A recomputed and
a printed interval are "consistent within rounding" when they intersect
(closed), otherwise "different", with ``d`` = (recomputed midpoint - printed
midpoint)/printed midpoint. A value printed with "about", "approximately"
or "almost" is transcribed with its qualifier and used, where a reading
needs it, as an exact point, never as an interval; a comparison with such
an input gets ``d`` and no word. A negative printed number is used by its
magnitude. pi is enclosed by [3.141592653589793, 3.141592653589794].

Every interval in ``readings.json`` gives its endpoints as exact fractions
(``"p/q"``) and as floats; quantities under a square root give the exact
squared interval and float square roots.

Exit codes: 0 record written; 2 invalid input (unknown or missing keys, a
non-decimal string where an interval is needed, a PDF whose sha256 differs
with ``--sources-dir``, an existing output directory) or any other error.
Level (a) has no exit 1: its readings are reported, not judged. ``model``
and ``summary``: 0 every judged V-C passes (and the overlap, if given), 1
one fails with the records written, 2 invalid input (a pin that differs
included) or any other error. ``closed-loop``: 0 every unit ran, 2 invalid
input or any error (a unit error included). ``closed-loop-summary``: 0
completeness, rc_identity, D1 and D2 pass (and the overlap, if given), 1 one
fails with the records written, 2 invalid input (an RC record or a
transcription that differs from its pin included) or any other error.

Nothing in this file is a host name, an account, a home path or a
repository URL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parents[1]

SCHEMA = 'msrnoise.void.msre_replication.ra'
TASK = 'TASK-20261025-07 RA'
PRINTED_FORMAT = 'msrnoise-msre-void-printed/1'
DEFAULT_PRINTED = 'configs/void/msre_printed.yaml'
DASH = '—'          # a Table 5 dash as printed (em dash)

PI_LO = Fraction('3.141592653589793')
PI_HI = Fraction('3.141592653589794')
F0 = Fraction('0.025')   # fundamental of the 40 s sawtooth (cps), n = f/F0

SOURCE_IDS = ('TM2315', 'TM2318')
TOP_KEYS = {'format', 'msrnoise_values_seen', 'sources', 'tables', 'items'}
SOURCE_KEYS = {'file', 'sha256', 'url', 'citation'}
TABLE_KEYS = {'source', 'page', 'title', 'columns', 'rows'}
ITEM_KEYS = {'id', 'source', 'page', 'locator', 'printed', 'value', 'qualifier'}
QUALIFIERS = (None, 'about', 'approximately', 'almost')

TABLES = {
    'tm2318_table1': ('TM2318', 38, ('frequency_cps', 'G', 'coherence')),
    'tm2318_table2': ('TM2318', 38, ('frequency_cps', 'G')),
    'tm2318_table3': ('TM2318', 38, ('frequency_cps', 'G', 'coherence')),
    'tm2318_table4': ('TM2318', 40, ('frequency_cps', 'model_A', 'model_B')),
    'tm2318_table5': ('TM2318', 40, ('frequency_cps', 'analog_A', 'analog_B', 'd_analog_cpsd_A',
                                     'd_analog_cpsd_B', 'fourco_A', 'fourco_B', 'cabs_A',
                                     'cabs_B')),
}
SCHEMES = ('analog', 'd_analog_cpsd', 'fourco', 'cabs')
MODELS = ('A', 'B')
SCHEME_TABLE = {'d_analog_cpsd': 'tm2318_table1', 'fourco': 'tm2318_table2',
                'cabs': 'tm2318_table3'}

# item id -> (source, page, number of values a reading uses; None = any)
ITEMS = {
    'tm2318_p40_vf_ref': ('TM2318', 40, 1),
    'tm2318_p31_ppsd_calculated': ('TM2318', 31, 1),
    'tm2318_p31_ppsd_analyzer': ('TM2318', 31, 1),
    'tm2318_p31_ppsd_deviation': ('TM2318', 31, 1),
    'tm2318_p33_npsd_eq49': ('TM2318', 33, 1),
    'tm2318_p33_npsd_used': ('TM2318', 33, 1),
    'tm2318_p33_ppsd_used': ('TM2318', 33, 1),
    'tm2318_p33_g_analog': ('TM2318', 33, 1),
    'tm2318_p39_mean_model_A': ('TM2318', 39, 1),
    'tm2318_p39_mean_model_B': ('TM2318', 39, 1),
    'tm2318_p39_loop_time': ('TM2318', 39, 1),
    'tm2318_p39_loop_frequency': ('TM2318', 39, 1),
    'tm2318_p22_rise': ('TM2318', 22, 1),
    'tm2318_p22_rise_time': ('TM2318', 22, None),
    'tm2318_p22_period_reproducibility': ('TM2318', 22, None),
    'tm2318_p17_circulating_loss': ('TM2318', 17, 2),
    'tm2318_p17_beta_static': ('TM2318', 17, 1),
    'tm2318_p18_beta_circulating': ('TM2318', 18, 1),
    'tm2318_p18_beta_model': ('TM2318', 18, None),
    'tm2318_p18_beta_prince': ('TM2318', 18, None),
    'tm2318_p21_release': ('TM2318', 21, None),
    'tm2318_p21_void_estimated': ('TM2318', 21, None),
    'tm2318_p21_void_model_A': ('TM2318', 21, 1),
    'tm2318_p21_void_model_B': ('TM2318', 21, 1),
    'tm2318_p42_snr': ('TM2318', 42, None),
    'tm2318_p42_bracket': ('TM2318', 42, None),
    'tm2315_p4_void_reactivity': ('TM2315', 4, 1),
    'tm2315_p4_void_engel_prince': ('TM2315', 4, None),
    'tm2315_p4_stripping_efficiency': ('TM2315', 4, None),
    'tm2315_p8_sampling_rate': ('TM2315', 8, None),
    'tm2315_p8_duration': ('TM2315', 8, None),
    'tm2315_p8_values': ('TM2315', 8, None),
    'tm2315_p8_resolution': ('TM2315', 8, None),
    'tm2315_p8_intervals': ('TM2315', 8, None),
    'tm2315_p8_sd_interval': ('TM2315', 8, None),
    'tm2315_p15_pressure_noise': ('TM2315', 15, None),
    'tm2315_p15_fall_measured': ('TM2315', 15, None),
    'tm2315_p15_fall_calculated': ('TM2315', 15, None),
    'tm2315_p15_fall_band': ('TM2315', 15, None),
    'tm2315_p15_square_band': ('TM2315', 15, None),
    'tm2315_p16_reproducibility': ('TM2315', 16, None),
    'tm2315_p16_precision': ('TM2315', 16, None),
    'tm2315_p16_npsd_band': ('TM2315', 16, None),
    'tm2315_p19_factor_9psig': ('TM2315', 19, None),
    'tm2315_p19_factor_5psig': ('TM2315', 19, None),
    'tm2315_p19_pressure_high': ('TM2315', 19, None),
    'tm2315_p19_temperatures': ('TM2315', 19, None),
    'tm2315_p19_pressure_normal': ('TM2315', 19, None),
    'tm2315_p24_void_for_knet': ('TM2315', 24, 1),
    'tm2315_p24_salt_displaced': ('TM2315', 24, None),
    'tm2315_p26_dv_accuracy': ('TM2315', 26, None),
    'tm2315_p27_fit_v0_0': ('TM2315', 27, 1),
    'tm2315_p27_fit_v0_0p1': ('TM2315', 27, 1),
    'tm2315_p27_abscissa_scale': ('TM2315', 27, 1),
    'tm2315_p27_v0_assumed': ('TM2315', 27, None),
    'tm2315_p27_v0_zero': ('TM2315', 27, None),
    'tm2315_p17_fig4_void_low': ('TM2315', 17, None),
    'tm2315_p17_fig4_void_high': ('TM2315', 17, None),
    'tm2315_p11_fig2_legend': ('TM2315', 11, None),
    'tm2315_p23_fig8_legend_max': ('TM2315', 23, None),
    'tm2315_p23_fig8_legend_min': ('TM2315', 23, None),
    'tm2315_p25_fig9_knet_axis': ('TM2315', 25, 2),
}
# items whose numbers a reading takes as intervals: they must not be qualified
INTERVAL_ITEMS = (
    'tm2318_p40_vf_ref', 'tm2318_p31_ppsd_calculated', 'tm2318_p31_ppsd_analyzer',
    'tm2318_p31_ppsd_deviation', 'tm2318_p33_npsd_eq49', 'tm2318_p33_npsd_used',
    'tm2318_p33_ppsd_used', 'tm2318_p33_g_analog', 'tm2318_p39_mean_model_A',
    'tm2318_p39_mean_model_B', 'tm2318_p39_loop_frequency', 'tm2318_p17_circulating_loss',
    'tm2318_p17_beta_static', 'tm2318_p18_beta_circulating', 'tm2318_p21_void_model_A',
    'tm2318_p21_void_model_B', 'tm2315_p4_void_reactivity', 'tm2315_p27_fit_v0_0',
    'tm2315_p27_fit_v0_0p1', 'tm2315_p27_abscissa_scale', 'tm2315_p25_fig9_knet_axis')
# items whose number a reading takes as an exact point: they must be qualified
POINT_ITEMS = ('tm2318_p39_loop_time', 'tm2318_p22_rise', 'tm2315_p24_void_for_knet')

HEADLINE_ALL = 'the printed void bracket follows from the printed inputs'

_DECIMAL_RE = re.compile(r'^([+-]?)(\d+)(?:\.(\d+))?(?: x 10\^([+-]?\d+))?$')


class UsageError(Exception):
    """Invalid input: exit 2."""


# ===========================================================================
# small helpers
# ===========================================================================
def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _blas_kernel_fields() -> dict:
    """The driver record's kernel fields (TASK-20261128-01 P2, D2): ``blas_kernel``
    the OpenBLAS core numpy has loaded in this process
    (``msrnoise.synthesis._blas_kernel()``, the name the gateway probes) and
    ``blas_kernel_asked`` the ``OPENBLAS_CORETYPE`` asked for (``'native'``
    when unset). Where the probe cannot read the core, ``blas_kernel`` is None
    and ``blas_kernel_reason`` says why (the summaries then fail the driver
    record as missing ``blas_kernel``). Records before this phase carry the
    asked kernel as ``blas_kernel`` and no ``blas_kernel_asked``."""
    asked = os.environ.get('OPENBLAS_CORETYPE') or 'native'
    try:
        import numpy  # noqa: F401  (the OpenBLAS the probe reads is numpy's, loaded here)
        from msrnoise import synthesis
        kernel, reason = synthesis._blas_kernel()
    except Exception as exc:                   # noqa: BLE001 - provenance only
        kernel, reason = None, f'the probe failed ({type(exc).__name__}: {exc})'
    out = dict(blas_kernel=kernel or None, blas_kernel_asked=asked)
    if not kernel:
        out['blas_kernel_reason'] = reason or 'the probe returned no kernel name'
    return out


def _driver_kernel_view(driver, keys) -> dict:
    """``{k: driver.get(k) for k in keys}`` plus ``blas_kernel_asked`` when the
    driver record has it (records before TASK-20261128-01 P2 do not)."""
    view = {k: driver.get(k) for k in keys}
    if isinstance(driver, dict) and 'blas_kernel_asked' in driver:
        view['blas_kernel_asked'] = driver['blas_kernel_asked']
    return view


def _scrub(text: str) -> str:
    out = text.replace(str(_REPO), '<repo>')
    home = os.environ.get('HOME')
    if home:
        out = out.replace(home, '<home>')
    return out


def _git(args, strip: bool = True) -> str | None:
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    proc = subprocess.run(['git', '-C', str(_REPO)] + list(args), env=env,
                          capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() if strip else proc.stdout


def tree_identity() -> dict:
    commit = _git(['rev-parse', 'HEAD'])
    if commit is None or len(commit) != 40:
        raise UsageError('git rev-parse HEAD failed in the tree')
    status = _git(['status', '--porcelain'], strip=False)   # keep the leading space of ' M path'
    return dict(commit=commit, tree=_git(['rev-parse', 'HEAD^{tree}']), dirty=bool(status),
                dirty_paths=(sorted(line[3:] for line in status.splitlines())
                             if status else []))


def _frac(x: Fraction) -> str:
    return f'{x.numerator}/{x.denominator}'


# ===========================================================================
# printed numbers and intervals
# ===========================================================================
def parse_printed(text, where: str) -> tuple[Fraction, Fraction]:
    """(s, q) of a printed decimal string: value and unit of its last digit.

    Accepted: ``[+-]digits[.digits][ x 10^[+-]digits]``; anything else
    raises ``UsageError``. The digits are counted on the string, so
    "0.0050" has q = 1e-4.
    """
    if not isinstance(text, str):
        raise UsageError(f'{where}: a printed decimal string is required, got {text!r}')
    m = _DECIMAL_RE.match(text)
    if not m:
        raise UsageError(f'{where}: not a printed decimal string: {text!r}')
    sign, whole, frac, exp = m.groups()
    frac = frac or ''
    scale = Fraction(10) ** int(exp) if exp is not None else Fraction(1)
    s = Fraction(int(whole + frac), 10 ** len(frac)) * scale
    if sign == '-':
        s = -s
    q = Fraction(1, 10 ** len(frac)) * scale
    return s, q


class Interval:
    """A closed interval [lo, hi] of exact rationals."""

    __slots__ = ('lo', 'hi')

    def __init__(self, lo, hi):
        lo, hi = Fraction(lo), Fraction(hi)
        if lo > hi:
            raise ValueError(f'interval with lo > hi: {lo} > {hi}')
        self.lo, self.hi = lo, hi

    @classmethod
    def point(cls, x) -> 'Interval':
        return cls(x, x)

    @classmethod
    def printed(cls, text, where: str, *, magnitude: bool = False) -> 'Interval':
        s, q = parse_printed(text, where)
        if magnitude:
            s = abs(s)
        return cls(s - q / 2, s + q / 2)

    @property
    def mid(self) -> Fraction:
        return (self.lo + self.hi) / 2

    def _pos(self, other: 'Interval') -> None:
        if self.lo < 0 or other.lo < 0:
            raise ValueError('product or quotient of an interval that is not positive')

    def __mul__(self, other):
        other = other if isinstance(other, Interval) else Interval.point(other)
        self._pos(other)
        return Interval(self.lo * other.lo, self.hi * other.hi)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = other if isinstance(other, Interval) else Interval.point(other)
        self._pos(other)
        if other.lo == 0:
            raise ValueError('division by an interval that contains 0')
        return Interval(self.lo / other.hi, self.hi / other.lo)

    def __rtruediv__(self, other):
        return Interval.point(other) / self

    def __add__(self, other):
        other = other if isinstance(other, Interval) else Interval.point(other)
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other):
        other = other if isinstance(other, Interval) else Interval.point(other)
        return Interval(self.lo - other.hi, self.hi - other.lo)

    def square(self) -> 'Interval':
        if self.lo < 0:
            raise ValueError('square of an interval that is not positive')
        return Interval(self.lo * self.lo, self.hi * self.hi)

    def intersects(self, other: 'Interval') -> bool:
        return self.lo <= other.hi and other.lo <= self.hi

    def record(self) -> dict:
        return dict(lo=_frac(self.lo), hi=_frac(self.hi), lo_float=float(self.lo),
                    hi_float=float(self.hi), mid_float=float(self.mid))

    def sqrt_record(self) -> dict:
        """A quantity known by its square: the exact squared interval and float roots."""
        lo, hi = float(self.lo) ** 0.5, float(self.hi) ** 0.5
        return dict(squared=self.record(), lo_float=lo, hi_float=hi, mid_float=(lo + hi) / 2)


def mean(intervals) -> Interval:
    xs = list(intervals)
    return Interval(sum(x.lo for x in xs) / len(xs), sum(x.hi for x in xs) / len(xs))


def weighted_mean(pairs) -> Interval:
    """sum w x / sum w over (w, x) with w > 0: monotone in each x."""
    pairs = list(pairs)
    W = sum(w for w, _ in pairs)
    return Interval(sum(w * x.lo for w, x in pairs) / W, sum(w * x.hi for w, x in pairs) / W)


def compare(recomputed: Interval, printed_text: str, where: str, *, qualified=(),
            scale=Fraction(1)) -> dict:
    """Recomputed interval against a printed string by the interval rule
    (the printed value and its interval multiplied by ``scale``)."""
    s, _ = parse_printed(printed_text, where)
    p = Interval.printed(printed_text, where, magnitude=True) * scale
    s = abs(s) * scale
    d = (recomputed.mid - s) / s
    out = dict(recomputed=recomputed.record(), printed=printed_text, printed_interval=p.record(),
               d=float(d), d_exact=_frac(d))
    if qualified:
        out.update(word=None, word_reason='qualified input: ' + ', '.join(qualified))
    else:
        out['word'] = ('consistent within rounding' if recomputed.intersects(p) else 'different')
    return out


def compare_sqrt(squared: Interval, printed_text: str, where: str) -> dict:
    """sqrt(squared) against a printed string: compared by squaring the printed interval."""
    s, _ = parse_printed(printed_text, where)
    p = Interval.printed(printed_text, where)
    lo, hi = float(squared.lo) ** 0.5, float(squared.hi) ** 0.5
    d = ((lo + hi) / 2 - float(s)) / float(s)
    return dict(recomputed=squared.sqrt_record(), printed=printed_text,
                printed_interval=p.record(), printed_squared=p.square().record(), d=d,
                word=('consistent within rounding' if squared.intersects(p.square())
                      else 'different'))


# ===========================================================================
# loader (unknown and missing keys refused)
# ===========================================================================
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


def load_printed(path) -> dict:
    """The checked transcription with its sha256 and path."""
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
    if cfg['format'] != PRINTED_FORMAT:
        raise UsageError(f'config format must be {PRINTED_FORMAT!r}')
    if cfg['msrnoise_values_seen'] is not False:
        raise UsageError('config msrnoise_values_seen must be false')
    _keys(cfg['sources'], 'sources', set(SOURCE_IDS))
    for sid in SOURCE_IDS:
        src = cfg['sources'][sid]
        _keys(src, f'sources.{sid}', SOURCE_KEYS)
        for k in ('file', 'url', 'citation'):
            _text(src[k], f'sources.{sid}.{k}')
        if '/' in src['file'] or '\\' in src['file']:
            raise UsageError(f'sources.{sid}.file must be a file name')
        if not (isinstance(src['sha256'], str) and re.fullmatch(r'[0-9a-f]{64}', src['sha256'])):
            raise UsageError(f'sources.{sid}.sha256 must be 64 lowercase hex digits')
    _keys(cfg['tables'], 'tables', set(TABLES))
    for tid, (sid, page, cols) in TABLES.items():
        t = cfg['tables'][tid]
        _keys(t, f'tables.{tid}', TABLE_KEYS)
        if t['source'] != sid or _page(t['page'], f'tables.{tid}.page') != page:
            raise UsageError(f'tables.{tid}: source and page must be {sid} p. {page}')
        _text(t['title'], f'tables.{tid}.title')
        if t['columns'] != list(cols):
            raise UsageError(f'tables.{tid}.columns must be {list(cols)}')
        if not isinstance(t['rows'], list) or not t['rows']:
            raise UsageError(f'tables.{tid}.rows: a nonempty list is required')
        seen = set()
        for i, row in enumerate(t['rows']):
            w = f'tables.{tid}.rows[{i}]'
            if not isinstance(row, list) or len(row) != len(cols):
                raise UsageError(f'{w}: {len(cols)} strings are required')
            for j, cell in enumerate(row):
                if not isinstance(cell, str):
                    raise UsageError(f'{w}[{j}]: a string is required')
                if cell == DASH and j > 0 and tid == 'tm2318_table5':
                    continue
                parse_printed(cell, f'{w}[{j}]')
            if row[0] in seen:
                raise UsageError(f'{w}: duplicate frequency {row[0]!r}')
            seen.add(row[0])
    items = cfg['items']
    if not isinstance(items, list):
        raise UsageError('items: a list is required')
    by_id = {}
    for i, it in enumerate(items):
        w = f'items[{i}]'
        _keys(it, w, ITEM_KEYS)
        iid = it['id']
        if iid not in ITEMS:
            raise UsageError(f'{w}: unknown item id {iid!r}')
        if iid in by_id:
            raise UsageError(f'{w}: duplicate item id {iid!r}')
        sid, page, nval = ITEMS[iid]
        if it['source'] != sid or _page(it['page'], f'{w}.page') != page:
            raise UsageError(f'{w} ({iid}): source and page must be {sid} p. {page}')
        _text(it['locator'], f'{w}.locator')
        _text(it['printed'], f'{w}.printed')
        if it['qualifier'] not in QUALIFIERS:
            raise UsageError(f'{w}.qualifier must be one of {QUALIFIERS}')
        if not isinstance(it['value'], list):
            raise UsageError(f'{w}.value: a list of printed decimal strings is required')
        for j, v in enumerate(it['value']):
            parse_printed(v, f'{w}.value[{j}]')
            if v not in it['printed']:
                raise UsageError(f'{w}.value[{j}] {v!r} does not occur in printed '
                                 f'{it["printed"]!r}')
        if nval is not None and len(it['value']) != nval:
            raise UsageError(f'{w} ({iid}): {nval} value(s) required')
        by_id[iid] = it
    missing = sorted(set(ITEMS) - set(by_id))
    if missing:
        raise UsageError(f'items: missing item ids {missing}')
    for iid in INTERVAL_ITEMS:
        if by_id[iid]['qualifier'] is not None:
            raise UsageError(f'item {iid}: a reading takes it as an interval; it must not be '
                             'qualified')
    for iid in POINT_ITEMS:
        if by_id[iid]['qualifier'] is None:
            raise UsageError(f'item {iid}: expected a qualified value')
    try:
        rel = p.resolve().relative_to(_REPO.resolve()).as_posix()
    except ValueError:
        rel = None
    return dict(cfg=cfg, items=by_id, sha256=_sha256_bytes(raw), path=rel or _scrub(str(p)))


def check_sources(cfg: dict, sources_dir) -> dict:
    """The PDF pins, checked against ``sources_dir`` when given."""
    out = {}
    for sid in SOURCE_IDS:
        src = cfg['sources'][sid]
        rec = dict(file=src['file'], sha256_pinned=src['sha256'], url=src['url'],
                   checked=False, sha256_found=None)
        if sources_dir is not None:
            pdf = Path(sources_dir) / src['file']
            if not pdf.is_file():
                raise UsageError(f'source {sid} missing: {_scrub(str(pdf))}')
            got = _sha256_file(pdf)
            if got != src['sha256']:
                raise UsageError(f'source {sid} sha256 mismatch: {got} != pinned {src["sha256"]}')
            rec.update(checked=True, sha256_found=got)
        out[sid] = rec
    return out


# ===========================================================================
# readings A1-A8
# ===========================================================================
def _table(cfg, tid) -> dict:
    """{frequency string: {column: cell}} of a table."""
    t = cfg['tables'][tid]
    return {row[0]: dict(zip(t['columns'], row)) for row in t['rows']}


def _harmonic(f_text: str) -> int:
    n = Fraction(f_text) / F0
    if n.denominator != 1 or n < 1:
        raise UsageError(f'frequency {f_text!r} is not a harmonic of {F0} cps')
    return int(n)


def _val(items, iid, k=0) -> str:
    return items[iid]['value'][k]


def reading_a1(cfg, items) -> dict:
    t4 = _table(cfg, 'tm2318_table4')
    t5 = cfg['tables']['tm2318_table5']
    vf = Interval.printed(_val(items, 'tm2318_p40_vf_ref'), 'VF_ref')
    entries = []
    for row in t5['rows']:
        f = row[0]
        cells = dict(zip(t5['columns'], row))
        for scheme in SCHEMES:
            for model in MODELS:
                cell = cells[f'{scheme}_{model}']
                if cell == DASH:
                    continue
                if scheme == 'analog':
                    if f != '0.025':
                        raise UsageError('Table 5: an analog entry exists only at 0.025 cps')
                    g_text, g_loc = _val(items, 'tm2318_p33_g_analog'), 'TM2318 p. 33'
                else:
                    tg = _table(cfg, SCHEME_TABLE[scheme])
                    if f not in tg:
                        raise UsageError(f'Table 5 {scheme} at {f} cps has no |G| row')
                    g_text = tg[f]['G']
                    g_loc = f'TM2318 {cfg["tables"][SCHEME_TABLE[scheme]]["title"].split(".")[0]}'
                if f not in t4:
                    raise UsageError(f'Table 4 has no row at {f} cps')
                gc_text = t4[f][f'model_{model}']
                g_exp = Interval.printed(g_text, f'|G|_exp {scheme} {f}')
                g_calc = Interval.printed(gc_text, f'|G|_calc {model} {f}')
                v = g_exp * vf / g_calc
                c = compare(v, cell, f'Table 5 {scheme}_{model} {f}')
                entries.append(dict(scheme=scheme, model=model, frequency_cps=f,
                                    harmonic=_harmonic(f), G_exp=g_text, G_exp_from=g_loc,
                                    G_calc=gc_text, VF_ref=_val(items, 'tm2318_p40_vf_ref'),
                                    **c))
    if len(entries) != 26:
        raise UsageError(f'Table 5 must hold 26 entries, found {len(entries)}')

    def counts(key):
        out = {}
        for e in entries:
            k = str(e[key])
            o = out.setdefault(k, dict(entries=0, consistent=0, different=0))
            o['entries'] += 1
            o['consistent' if e['word'] == 'consistent within rounding' else 'different'] += 1
        return out

    return dict(formula='V = |G|_exp / |G|_calc x VF_ref (Eq. (57), TM2318 p. 37)',
                entries=entries, n_entries=len(entries),
                n_consistent=sum(e['word'] == 'consistent within rounding' for e in entries),
                counts_by_scheme=counts('scheme'), counts_by_harmonic=counts('harmonic'),
                counts_by_model=counts('model'))


def headline(a1: dict) -> dict:
    at_f0 = [e for e in a1['entries'] if e['frequency_cps'] == '0.025']
    if len(at_f0) != 8:
        raise UsageError(f'8 Table 5 entries at 0.025 cps expected, found {len(at_f0)}')
    diff = [e for e in at_f0 if e['word'] != 'consistent within rounding']
    if not diff:
        words, largest = HEADLINE_ALL, None
    else:
        worst = max(diff, key=lambda e: abs(Fraction(e['d_exact'])))
        largest = dict(scheme=worst['scheme'], model=worst['model'], d=worst['d'])
        words = (f'follows except {len(diff)} of the 8 entries at 0.025 cps '
                 f'(largest d = {100 * worst["d"]:+.1f} %)')
    return dict(words=words, entries_at_0p025=8, different=len(diff),
                different_entries=[dict(scheme=e['scheme'], model=e['model'], d=e['d'])
                                   for e in diff],
                largest=largest)


def reading_a2(cfg, items, a1) -> dict:
    eq49 = Interval.printed(_val(items, 'tm2318_p33_npsd_eq49'), 'p. 33 NPSD Eq. (49)')
    used = _val(items, 'tm2318_p33_npsd_used')
    ppsd = Interval.printed(_val(items, 'tm2318_p33_ppsd_used'), 'p. 33 PPSD')
    g_text = _val(items, 'tm2318_p33_g_analog')
    half = compare(eq49 / 2, used, 'p. 33 8.26e-9')
    g_sq = Interval.printed(used, 'p. 33 NPSD used') / ppsd
    modulus = compare_sqrt(g_sq, g_text, 'p. 33 |G|')
    g_full_sq = eq49 / ppsd
    factor_sq = eq49 / Interval.printed(used, 'p. 33 NPSD used')
    t4 = _table(cfg, 'tm2318_table4')
    vf = Interval.printed(_val(items, 'tm2318_p40_vf_ref'), 'VF_ref')
    t5 = _table(cfg, 'tm2318_table5')['0.025']
    voids = {}
    for model in MODELS:
        gc = Interval.printed(t4['0.025'][f'model_{model}'], f'Table 4 {model}')
        v_sq = g_full_sq * (vf / gc).square()
        rec = v_sq.sqrt_record()
        rec['printed_table5'] = t5[f'analog_{model}']
        rec['ratio_to_printed_float'] = rec['mid_float'] / float(Fraction(t5[f'analog_{model}']))
        voids[model] = rec
    return dict(half=dict(expression='1.652e-8 / 2 against 8.26e-9', **half),
                modulus=dict(expression='sqrt(8.26e-9 / 5.0e-3) against 0.00128', **modulus),
                without_half=dict(
                    expression='sqrt(1.652e-8 / 5.0e-3)', G=g_full_sq.sqrt_record(),
                    factor_on_analog_voids=dict(expression='sqrt(1.652e-8 / 8.26e-9)',
                                                **factor_sq.sqrt_record()),
                    analog_voids=voids))


def reading_a3(items) -> dict:
    a_text = _val(items, 'tm2318_p22_rise')
    a = Fraction(a_text)                       # qualified ("about 0.3 psi"): an exact point
    pi = Interval(PI_LO, PI_HI)
    p_calc = Interval.point(a * a) / (Interval.point(2) * pi.square())
    calc = _val(items, 'tm2318_p31_ppsd_calculated')
    meas = _val(items, 'tm2318_p31_ppsd_analyzer')
    q = [f'about {a_text} psi (TM2318 p. 22)']
    out = dict(amplitude_psi=a_text, amplitude_qualifier=items['tm2318_p22_rise']['qualifier'],
               pi_enclosure=[str(PI_LO), str(PI_HI)],
               fundamental_power=dict(expression='a^2 / (2 pi^2)', **p_calc.record()),
               against_calculated=compare(p_calc, calc, 'p. 31 0.0045', qualified=q),
               against_analyzer=compare(p_calc, meas, 'p. 31 0.0050', qualified=q))
    amps = {}
    for key, text in (('calculated', calc), ('analyzer', meas)):
        a_sq = Interval.point(2) * pi.square() * Interval.printed(text, f'p. 31 {text}')
        amps[key] = dict(printed=text, expression='a^2 = 2 pi^2 PPSD', **a_sq.sqrt_record())
    out['amplitude_giving'] = amps
    c = Interval.printed(calc, 'p. 31 0.0045')
    m = Interval.printed(meas, 'p. 31 0.0050')
    dev = _val(items, 'tm2318_p31_ppsd_deviation')
    pct = Interval.point(100)
    out['deviation_over_calculated'] = dict(
        expression='(0.0050 - 0.0045) / 0.0045 x 100 against 10 (%)',
        **compare((m - c) / c * pct, dev, 'p. 31 10%'))
    out['deviation_over_analyzer'] = dict(
        expression='(0.0050 - 0.0045) / 0.0050 x 100 against 10 (%)',
        **compare((m - c) / m * pct, dev, 'p. 31 10%'))
    # Eq. (50): ideal sawtooth of peak-to-peak a, x(t) = a (t/T - 1/2), has
    # b_k = -a/(pi k): P_k/P_1 = (b_k/b_1)^2 = 1/k^2 exactly (pi and a cancel).
    eq50 = []
    for k in range(1, 7):
        b_k_over = Fraction(-1, k)          # b_k pi / a
        ratio = (b_k_over / Fraction(-1, 1)) ** 2
        eq50.append(dict(k=k, ideal_ratio=_frac(ratio), eq50=_frac(Fraction(1, k * k)),
                         equal=(ratio == Fraction(1, k * k))))
    out['eq50'] = dict(reading='n = f/f0, n = 1 the fundamental (P_0 of Eq. (50) is P_1)',
                       harmonics=eq50, all_equal=all(e['equal'] for e in eq50))
    return out


def reading_a4(cfg, items, a1) -> dict:
    t5 = _table(cfg, 'tm2318_table5')['0.025']
    out = {}
    for model in MODELS:
        target = _val(items, f'tm2318_p39_mean_model_{model}')
        printed = [Interval.printed(t5[f'{s}_{model}'], f'Table 5 {s}_{model}') for s in SCHEMES]
        a1m = [Interval(Fraction(e['recomputed']['lo']), Fraction(e['recomputed']['hi']))
               for e in a1['entries'] if e['frequency_cps'] == '0.025' and e['model'] == model]
        if len(a1m) != 4:
            raise UsageError('A4: four A1 entries per model at 0.025 cps are required')
        out[model] = dict(
            target=target,
            mean_of_printed=dict(entries=[t5[f'{s}_{model}'] for s in SCHEMES],
                                 **compare(mean(printed), target, f'p. 39 {model}')),
            mean_of_a1=dict(note='midpoint = mean of the four A1 midpoints',
                            **compare(mean(a1m), target, f'p. 39 {model}')))
    return out


def reading_a5(cfg, items) -> dict:
    t5 = cfg['tables']['tm2318_table5']
    by_model = {m: [] for m in MODELS}
    for row in t5['rows']:
        cells = dict(zip(t5['columns'], row))
        n = _harmonic(row[0])
        w = Fraction(1, n * n)
        for scheme in SCHEMES:
            for model in MODELS:
                cell = cells[f'{scheme}_{model}']
                if cell != DASH:
                    by_model[model].append((scheme, n, w,
                                            Interval.printed(cell, f'Table 5 {scheme}')))
    out = {}
    for model in MODELS:
        target = _val(items, f'tm2318_p39_mean_model_{model}')
        rows = by_model[model]
        pooled = weighted_mean((w, x) for _, _, w, x in rows)
        per_scheme = {}
        for scheme in SCHEMES:
            sel = [(w, x) for s, _, w, x in rows if s == scheme]
            per_scheme[scheme] = dict(n_entries=len(sel), **weighted_mean(sel).record())
        sec = mean(Interval(Fraction(v['lo']), Fraction(v['hi'])) for v in per_scheme.values())
        out[model] = dict(target=target, n_entries=len(rows),
                          weights='1/n^2, n = f/0.025',
                          primary_pooled=compare(pooled, target, f'p. 39 {model}'),
                          secondary=dict(per_scheme=per_scheme,
                                         mean_of_schemes=compare(sec, target, f'p. 39 {model}')))
    return out


def reading_a6(items) -> dict:
    static = Interval.printed(_val(items, 'tm2318_p17_beta_static'), 'p. 17 0.00666')
    loss_text, pm_text = items['tm2318_p17_circulating_loss']['value']
    loss = Interval.printed(loss_text, 'p. 17 0.212') / 100        # % dk/k -> dk/k
    s_pm, _ = parse_printed(pm_text, 'p. 17 0.004')
    pm = abs(s_pm) / 100
    carried = Interval(loss.lo - pm, loss.hi + pm)
    target = _val(items, 'tm2318_p18_beta_circulating')
    return dict(expression='0.00666 - 0.212e-2 against 0.00454',
                rounding_only=compare(static - loss, target, 'p. 18 0.00454'),
                with_pm_carried=dict(loss_interval=carried.record(),
                                     note='[0.2115 - 0.004, 0.2125 + 0.004] % dk/k',
                                     **compare(static - carried, target, 'p. 18 0.00454')))


def reading_a7(items) -> dict:
    a0 = Interval.printed(_val(items, 'tm2315_p27_fit_v0_0'), 'Fig. 10 4.34e-6')
    a1 = Interval.printed(_val(items, 'tm2315_p27_fit_v0_0p1'), 'Fig. 10 1.17e-6')
    scale = _val(items, 'tm2315_p27_abscissa_scale')
    ratio = dict(expression='4.34e-6 / 1.17e-6 beside the abscissa scale 3.7e-6 x 1e+6',
                 **compare(a0 / a1, scale, 'Fig. 10 3.7e-6', scale=Fraction(10) ** 6))
    void = Fraction(_val(items, 'tm2315_p24_void_for_knet'))          # qualified: a point
    coef = Interval.printed(_val(items, 'tm2315_p4_void_reactivity'), 'p. 4 -0.18',
                            magnitude=True)
    knet = coef * void
    axis = items['tm2315_p25_fig9_knet_axis']['value']
    axis_end = Interval.printed(axis[1], 'Fig. 9 -0.28', magnitude=True)
    knet_rec = dict(expression='1.5 (vol %, about) x 0.18 (% dk/k per vol %), magnitude',
                    value=knet.record(), axis_labels=list(axis),
                    fraction_of_axis_span=(knet / axis_end).record(),
                    word=None, word_reason='beside an axis; qualified input: about 1.5 vol %')
    t_loop = Fraction(_val(items, 'tm2318_p39_loop_time'))              # qualified: a point
    loop = dict(expression='1 / 25 s against 0.05 cps',
                **compare(Interval.point(1 / t_loop), _val(items, 'tm2318_p39_loop_frequency'),
                          'p. 39 0.05 cps', qualified=['about 25 sec (TM2318 p. 39)']))
    return dict(alpha_ratio=ratio, knet_of_voids=knet_rec, loop_frequency=loop)


def reading_a8(cfg, items) -> dict:
    t4 = cfg['tables']['tm2318_table4']
    table4 = []
    for row in t4['rows']:
        a = Interval.printed(row[1], f'Table 4 A {row[0]}')
        b = Interval.printed(row[2], f'Table 4 B {row[0]}')
        table4.append(dict(frequency_cps=row[0], A=row[1], B=row[2], A_over_B=(a / b).record(),
                           B_over_A=(b / a).record()))
    t5 = _table(cfg, 'tm2318_table5')['0.025']
    table5 = {s: dict(A=t5[f'{s}_A'], B=t5[f'{s}_B'],
                      A_over_B=(Interval.printed(t5[f'{s}_A'], 'Table 5 A')
                                / Interval.printed(t5[f'{s}_B'], 'Table 5 B')).record())
              for s in SCHEMES}
    ra = Interval.printed(_val(items, 'tm2318_p21_void_model_A'), 'p. 21 2.5')
    rb = Interval.printed(_val(items, 'tm2318_p21_void_model_B'), 'p. 21 1.6')
    return dict(table4=table4, table5_at_0p025=table5,
                pressure_release=dict(expression='2.5 / 1.6', **(ra / rb).record()))


def compute_readings(loaded: dict) -> dict:
    cfg, items = loaded['cfg'], loaded['items']
    try:
        a1 = reading_a1(cfg, items)
        out = dict(A1=a1, A2=reading_a2(cfg, items, a1), A3=reading_a3(items),
                   A4=reading_a4(cfg, items, a1), A5=reading_a5(cfg, items),
                   A6=reading_a6(items), A7=reading_a7(items), A8=reading_a8(cfg, items))
    except ValueError as exc:
        raise UsageError(f'arithmetic refused an input: {exc}') from exc
    out['headline'] = headline(a1)
    return out


# ===========================================================================
# refit (phase RB, level b): readings B1-B8 on the digitized figures
# ===========================================================================
RB_SCHEMA = 'msrnoise.void.msre_replication.rb'
RB_TASK = 'TASK-20261025-07 RB'
DIGITIZED_FORMAT = 'msrnoise-msre-void-digitized/1'
DEFAULT_DIGITIZED = 'configs/void/msre_digitized'
DIGITIZED_IDS = ('tm2315_fig04', 'tm2315_fig07', 'tm2315_fig08', 'tm2315_fig10',
                 'tm2318_fig03a', 'tm2318_fig09', 'tm2318_fig11')
SCALE_3P7 = '3.7 x 10^-6'                   # Fig. 10 abscissa scale ([2315] p. 27)
B4_SEED = 2026111202
B4_DRAWS = 10000
B4_FACTOR = (0.5, 1.5)                      # our reading of "+-50%" ([2315] p. 26)
B4_V0_TRUE = ('0', '0.1')
B4_V0_LIMIT = 0.05
B3_V0_BOUNDS = (0.0, 0.3)
B5_BAND = (Fraction(1, 2), Fraction(2))     # cps ([2315] pp. 16, 26)
B5_BINS = tuple(range(4, 18))
B6_BAND = (0.2, 3.0)                        # cps
B6_FALL = (0.2, 1.0)                        # cps
B7_FREQUENCY = '0.025'
B8_FREQUENCY = 0.025
B8_BAND = (0.5, 2.0)
B8_BANDWIDTH = dict(printed='0.0125', locator='[2318] p. 27 ("6.3 cps with a bandwidth of '
                                               '0.0125 cps")')
B8_VOIDS = ('0.023', '0.045')               # vol % ([2318] p. 42)
P_BOWL_PSIA = 19.696                        # stand-in G5 (5 psig + 1 atm), not printed
DIFF_STEP = 1e-6                            # central-difference step, times the u of the input


def load_digitized(directory) -> dict:
    """The seven digitized YAMLs (format, ids, and msrnoise_values_seen: false)."""
    d = Path(directory)
    if not d.is_absolute():
        d = (_REPO / d) if not d.exists() else d.resolve()
    if not d.is_dir():
        raise UsageError(f'digitized directory not found: {_scrub(str(d))}')
    out = {}
    for fid in DIGITIZED_IDS:
        p = d / f'{fid}.yaml'
        try:
            raw = p.read_bytes()
            doc = yaml.safe_load(raw)
        except (OSError, yaml.YAMLError) as exc:
            raise UsageError(f'digitized {fid}: unreadable: {exc}') from exc
        if not isinstance(doc, dict) or doc.get('format') != DIGITIZED_FORMAT:
            raise UsageError(f'digitized {fid}: format must be {DIGITIZED_FORMAT!r}')
        if doc.get('id') != fid:
            raise UsageError(f'digitized {fid}: id must equal the file stem')
        if doc.get('msrnoise_values_seen') is not False:
            raise UsageError(f'digitized {fid}: msrnoise_values_seen must be false')
        if not isinstance(doc.get('panels'), list) or not doc['panels']:
            raise UsageError(f'digitized {fid}: no panel')
        out[fid] = dict(doc=doc, sha256=_sha256_bytes(raw))
    extra = sorted(p.stem for p in d.glob('*.yaml') if p.stem not in DIGITIZED_IDS)
    if extra:
        raise UsageError(f'digitized directory holds unknown files: {extra}')
    return out


def _panel(dig, fid):
    return dig[fid]['doc']['panels'][0]


def _set(panel, sid):
    for ps in panel.get('point_sets') or []:
        if ps['id'] == sid:
            return ps
    raise UsageError(f'point set {sid!r} missing in panel {panel.get("id")!r}')


def _curve(panel, cid):
    for c in panel.get('curves') or []:
        if c['id'] == cid:
            return c
    raise UsageError(f'curve {cid!r} missing in panel {panel.get("id")!r}')


def _pts(ps, only_unflagged=False):
    return [p for p in ps['points'] if not (only_unflagged and p['ambiguous'])]


def _pin_check(dig, cfg) -> None:
    for fid, rec in dig.items():
        src = rec['doc'].get('source') or {}
        pin = cfg['sources'].get(src.get('id'))
        if pin is None or src.get('sha256') != pin['sha256'] or src.get('file') != pin['file']:
            raise UsageError(f'digitized {fid}: source pin differs from the transcription')


def _fnum(text: str) -> float:
    s, _ = parse_printed(text, text)
    return float(s)


def _grad(fun, xs, steps):
    """Central differences of fun at xs; step_i = DIFF_STEP x steps_i."""
    xs = [float(v) for v in xs]
    g = []
    for i, s in enumerate(steps):
        h = DIFF_STEP * float(s)
        if h == 0.0:
            g.append(0.0)
            continue
        up = list(xs)
        dn = list(xs)
        up[i] += h
        dn[i] -= h
        g.append((fun(up) - fun(dn)) / (2.0 * h))
    return g


def alpha_estimators(N, V) -> dict:
    """B2: alpha of NPSD-bar = alpha V^2 from points (N_i, V_i)."""
    import math
    s = [math.sqrt(n) for n in N]
    sum_vs = sum(v * si for v, si in zip(V, s))
    sum_v2 = sum(v * v for v in V)
    sum_v4 = sum(v ** 4 for v in V)
    # an estimator whose denominator is not positive is undefined (NaN here);
    # _b2_one writes it as null with a reason
    return dict(
        ls_in_V=(sum(N) / sum_vs) ** 2 if sum_vs > 0 else float('nan'),
        N_on_V2=sum(n * v * v for n, v in zip(N, V)) / sum_v4 if sum_v4 > 0 else float('nan'),
        sqrtN_on_V=(sum_vs / sum_v2) ** 2 if sum_v2 > 0 else float('nan'))


B2_UNDEFINED = {'ls_in_V': 'sum V sqrt(N) is not positive',
                'N_on_V2': 'sum V^4 is not positive',
                'sqrtN_on_V': 'sum V^2 is not positive'}


def b3_fit(N, dV) -> dict:
    """B3: dV_i = b sqrt(N_i) - V0, b > 0, V0 in [0, 0.3]; alpha = 1/b^2."""
    import math
    s = [math.sqrt(n) for n in N]
    n = len(s)
    S1, S2 = sum(s), sum(si * si for si in s)
    Y = sum(dV)
    YS = sum(y * si for y, si in zip(dV, s))
    b = (n * YS - S1 * Y) / (n * S2 - S1 * S1)
    c = (Y - b * S1) / n
    v0 = -c
    clamped = None
    if v0 < B3_V0_BOUNDS[0]:
        v0, clamped = B3_V0_BOUNDS[0], 'lower'
    elif v0 > B3_V0_BOUNDS[1]:
        v0, clamped = B3_V0_BOUNDS[1], 'upper'

    def resid(v):
        bb = sum((y + v) * si for y, si in zip(dV, s)) / S2
        return sum((y + v - bb * si) ** 2 for y, si in zip(dV, s)), bb

    r_min, b = resid(v0)
    r0, b0 = resid(0.0)
    r1, b1 = resid(0.1)
    out = dict(alpha=(1.0 / (b * b)) if b > 0 else None, b=b, V0=v0, clamped=clamped,
               b_positive=b > 0, R_min=r_min, R_V0_0=r0, R_V0_0p1=r1,
               ratio_R0_over_Rmin=r0 / r_min if r_min > 0 else None,
               ratio_R0p1_over_Rmin=r1 / r_min if r_min > 0 else None)
    # null values carry a reason (strict JSON: no NaN or Infinity in the record)
    reasons = []
    if not b > 0:
        reasons.append('alpha null: b is not positive')
    if not r_min > 0:
        reasons.append('ratios null: R_min is zero')
    if reasons:
        out['reason'] = '; '.join(reasons)
    return out


def b3_fit_many(s, dV):
    """B3 for many rows of dV (vectorized); returns (V0, b)."""
    import numpy as np
    s = np.asarray(s, dtype=float)
    dV = np.asarray(dV, dtype=float)
    n = s.size
    S1, S2 = s.sum(), (s * s).sum()
    Y = dV.sum(axis=1)
    YS = dV @ s
    b = (n * YS - S1 * Y) / (n * S2 - S1 * S1)
    v0 = -(Y - b * S1) / n
    v0 = np.clip(v0, B3_V0_BOUNDS[0], B3_V0_BOUNDS[1])
    b = ((dV + v0[:, None]) @ s) / S2
    return v0, b


def reading_b1(dig, items) -> dict:
    import math
    panel = _panel(dig, 'tm2315_fig10')
    scale = _fnum(_val(items, 'tm2315_p27_abscissa_scale'))
    out = {}
    for cid, iid in (('v0_0', 'tm2315_p27_fit_v0_0'), ('v0_0p1', 'tm2315_p27_fit_v0_0p1')):
        curve = _curve(panel, cid)
        alpha = _fnum(_val(items, iid))
        u = curve['reading']['uncertainty']['y']
        rows = []
        for n in curve['reading']['nodes']:
            if n.get('missing'):
                rows.append(dict(node=n['node'], missing=True, reason=n.get('reason')))
                continue
            v_pred = math.sqrt(scale * n['node'] / alpha)
            dev = n['y_value'] - v_pred
            rows.append(dict(node=n['node'], V_read=n['y_value'], V_printed_fit=v_pred,
                             deviation=dev, deviation_u=dev / u, within_2u=abs(dev) <= 2.0 * u,
                             ambiguous=n['ambiguous']))
        read = [r for r in rows if not r.get('missing')]
        out[cid] = dict(alpha_printed=_val(items, iid), u_V=u, nodes=rows,
                        n_nodes=len(read), n_within_2u=sum(r['within_2u'] for r in read),
                        n_unflagged=sum(not r['ambiguous'] for r in read),
                        n_unflagged_within_2u=sum(r['within_2u'] and not r['ambiguous']
                                                  for r in read),
                        n_missing=len(rows) - len(read))
    return dict(rule='V = sqrt(3.7e-6 x / alpha), alpha printed; within when |V_read - V| <= 2 u_V '
                     '(u_V the curve reading uncertainty)', curves=out)


def _b2_one(ps, alpha_printed: str, scale: float, only_unflagged: bool) -> dict:
    import math
    pts = _pts(ps, only_unflagged)
    ux = ps['reading']['uncertainty']['x']
    uy = ps['reading']['uncertainty']['y']
    xs = [p['x_value'] for p in pts]
    vs = [p['y_value'] for p in pts]
    n = len(pts)
    est = alpha_estimators([scale * x for x in xs], vs)
    out = {}
    for key in est:
        if not math.isfinite(est[key]):
            out[key] = dict(alpha=None, u_alpha=None, alpha_printed=alpha_printed,
                            difference=None, difference_u=None, word=None, factor=None,
                            reason=f'alpha null: {B2_UNDEFINED[key]}')
            continue

        def fun(z, key=key):
            return alpha_estimators([scale * x for x in z[:n]], z[n:])[key]
        g = _grad(fun, xs + vs, [ux] * n + [uy] * n)
        u_alpha = math.sqrt(sum((gi * ui) ** 2 for gi, ui in zip(g, [ux] * n + [uy] * n)))
        a_pr = _fnum(alpha_printed)
        if not math.isfinite(u_alpha):
            out[key] = dict(alpha=est[key], u_alpha=None, alpha_printed=alpha_printed,
                            difference=est[key] - a_pr, difference_u=None, word=None,
                            factor=est[key] / a_pr,
                            reason=f'u_alpha null: {B2_UNDEFINED[key]} at a central-difference '
                                   'step')
            continue
        out[key] = dict(alpha=est[key], u_alpha=u_alpha, alpha_printed=alpha_printed,
                        difference=est[key] - a_pr,
                        difference_u=(est[key] - a_pr) / u_alpha if u_alpha > 0 else None,
                        word=('consistent' if abs(est[key] - a_pr) <= 2.0 * u_alpha
                              else 'differs'),
                        factor=est[key] / a_pr)
    return dict(n_points=n, points=[dict(x=x, V=v) for x, v in zip(xs, vs)], estimators=out)


def reading_b2(dig, items) -> dict:
    panel = _panel(dig, 'tm2315_fig10')
    scale = _fnum(_val(items, 'tm2315_p27_abscissa_scale'))
    out = {}
    for sid, iid in (('v0_0', 'tm2315_p27_fit_v0_0'), ('v0_0p1', 'tm2315_p27_fit_v0_0p1')):
        ps = _set(panel, sid)
        a = _val(items, iid)
        out[sid] = dict(all=_b2_one(ps, a, scale, False),
                        unflagged=_b2_one(ps, a, scale, True),
                        u_x=ps['reading']['uncertainty']['x'], u_V=ps['reading']['uncertainty']['y'])
    return dict(estimators={'ls_in_V': 'minimize sum (V_i - sqrt(N_i/alpha))^2: alpha = (sum N / '
                                       'sum V sqrt(N))^2',
                            'N_on_V2': 'N on V^2 through the origin: alpha = sum N V^2 / sum V^4',
                            'sqrtN_on_V': 'sqrt(N) on V through the origin: alpha = (sum sqrt(N) V '
                                          '/ sum V^2)^2'},
                N='3.7e-6 x (x the Fig. 10 abscissa)',
                u_alpha='first order, central differences (step 1e-6 u), independent u_x, u_V per '
                        'point', consistent='|alpha - printed| <= 2 u_alpha', sets=out)


def reading_b3(dig, items) -> dict:
    panel = _panel(dig, 'tm2315_fig10')
    scale = _fnum(_val(items, 'tm2315_p27_abscissa_scale'))
    ps = _set(panel, 'v0_0')
    out = {}
    for tag, only in (('all', False), ('unflagged', True)):
        pts = _pts(ps, only)
        out[tag] = b3_fit([scale * p['x_value'] for p in pts], [p['y_value'] for p in pts])
        out[tag]['n_points'] = len(pts)
    return dict(model='dV_i = sqrt(N_i/alpha) - V0, alpha > 0, V0 in [0, 0.3] vol %, dV the V0 = 0 '
                      'ordinates', fits=out)


def reading_b4(dig, items) -> dict:
    import numpy as np
    panel = _panel(dig, 'tm2315_fig10')
    scale = _fnum(_val(items, 'tm2315_p27_abscissa_scale'))
    ps = _set(panel, 'v0_0')
    N = np.array([scale * p['x_value'] for p in ps['points']], dtype=float)
    if N.size != 6:
        raise UsageError(f'B4 needs the six V0 = 0 abscissas, found {N.size}')
    s = np.sqrt(N)
    rng = np.random.default_rng(B4_SEED)
    out = {}
    for v0_text, iid in zip(B4_V0_TRUE, ('tm2315_p27_fit_v0_0', 'tm2315_p27_fit_v0_0p1')):
        alpha = _fnum(_val(items, iid))
        v0 = float(Fraction(v0_text))
        dv_true = np.sqrt(N / alpha) - v0
        f = rng.uniform(B4_FACTOR[0], B4_FACTOR[1], size=(B4_DRAWS, N.size))
        v0_fit, b = b3_fit_many(s, dv_true[None, :] * f)
        out[v0_text] = dict(alpha_true=_val(items, iid), dV_true=dv_true.tolist(),
                            fraction_V0_fit_le_0p05=float(np.mean(v0_fit <= B4_V0_LIMIT)),
                            draws_b_not_positive=int(np.sum(b <= 0)),
                            V0_fit_quantiles=dict(zip(('p05', 'p25', 'p50', 'p75', 'p95'),
                                                      np.quantile(v0_fit, [0.05, 0.25, 0.5,
                                                                           0.75, 0.95]).tolist())))
    return dict(seed=B4_SEED, draws=B4_DRAWS, factor='independent uniform on [0.5, 1.5] per point',
                order='truth V0 = 0 first, then 0.1; one generator', truths=out)


def _nearest(points, x_target, log=True):
    import math
    key = (lambda p: abs(math.log10(p['x_value']) - math.log10(x_target))) if log else \
        (lambda p: abs(p['x_value'] - x_target))
    return min(points, key=key)


def reading_b5(dig, items) -> dict:
    out = {}
    p8 = _panel(dig, 'tm2315_fig08')
    hists = p8.get('histograms') or []
    if not hists:
        out['npsd_bar_fig8'] = dict(available=False, reason=p8.get('pending') or 'no bins read')
    else:
        spectra = {}
        for h in hists:
            bins = {b['k']: b for b in h['bins']}
            ws = b5_weights()
            flagged = {k: bins[k].get('reason') for k in B5_BINS
                       if k in bins and bins[k]['ambiguous']}
            missing = [k for k in B5_BINS if k not in bins or 'y_value' not in bins[k]]
            num = sum(float(ws[k]) * bins[k]['y_value'] for k in B5_BINS if k not in missing)
            den = sum(float(ws[k]) for k in B5_BINS if k not in missing)
            rec = dict(weights={str(k): f'{ws[k].numerator}/{ws[k].denominator}' for k in B5_BINS},
                       flagged_bins={str(k): v for k, v in flagged.items()},
                       missing_bins=missing)
            # card G, B5: an ambiguous bin makes the reading unavailable
            rec['available'] = not flagged and not missing
            if rec['available']:
                rec['npsd_bar'] = num / den
            else:
                rec['reason'] = f'ambiguous bins {sorted(flagged)}, missing bins {missing}'
            # round-1 convention (all stored values beside unflagged only): every
            # stored bin of 4..17, flagged ones included
            rec['npsd_bar_all_stored_bins'] = (num / den) if not missing else None
            spectra[h['id']] = rec
        out['npsd_bar_fig8'] = dict(available=any(v['available'] for v in spectra.values()),
                                    spectra=spectra)
    p7 = _panel(dig, 'tm2315_fig07')
    s9 = _set(p7, 'p9psig')
    s5 = _set(p7, 'p5psig')
    s3 = _set(p7, 'p3psig')
    a = _nearest(s9['points'], 1180.0, log=False)
    b = _nearest(s3['points'], 1225.0, log=False)
    out['fig7_beside'] = {
        '9psig_1180F': dict(T=a['x_value'], npsd_bar=a['y_value'], ambiguous=a['ambiguous']),
        '3psig_1225F': dict(T=b['x_value'], npsd_bar=b['y_value'], ambiguous=b['ambiguous'])}
    ratios = {}
    for name, ps, printed in (('9psig', s9, _val(items, 'tm2315_p19_factor_9psig')),
                              ('5psig', s5, _val(items, 'tm2315_p19_factor_5psig'))):
        hi = _nearest(ps['points'], 1225.0, log=False)
        rows = []
        for p in ps['points']:
            if abs(p['x_value'] - 1180.0) <= 2.0:
                rows.append(dict(T=p['x_value'], ratio=p['y_value'] / hi['y_value'],
                                 ambiguous=p['ambiguous'] or hi['ambiguous']))
        ratios[name] = dict(T_high=hi['x_value'], printed=printed, ratios=rows)
    out['fig7_ratios_1180_over_1225'] = ratios
    p10 = _panel(dig, 'tm2315_fig10')
    scale = _fnum(_val(items, 'tm2315_p27_abscissa_scale'))
    xs = [p['x_value'] for p in _set(p10, 'v0_0')['points']]
    out['fig10_extreme_npsd_bar'] = dict(min=scale * min(xs), max=scale * max(xs))
    out['rule'] = ('NPSD-bar = sum w_k NPSD_k / sum w_k, bins k = 4..17 spanning [(k - 1/2) d, '
                   '(k + 1/2) d] (owner ruling 2026-11-13), w = overlap with [0.5, 2.0] cps (7/30, '
                   '1, ..., 1, 17/30); an ambiguous bin makes it unavailable (card G); '
                   'npsd_bar_all_stored_bins includes the flagged bins (round-1 convention)')
    return out


def BIN_EDGES(k: int):
    """Bin k spans [(k - 1/2) d, (k + 1/2) d] (owner ruling 2026-11-13)."""
    d = Fraction(15, 128)
    return d * k - d / 2, d * k + d / 2


def b5_weights() -> dict:
    """Overlap of bins 4..17 with [0.5, 2.0] cps: 7/30, 1 (x 12), 17/30."""
    out = {}
    for k in B5_BINS:
        lo, hi = BIN_EDGES(k)
        out[k] = (min(hi, B5_BAND[1]) - max(lo, B5_BAND[0])) / (hi - lo)
    return out


def _interp_log(points, f):
    """y (decades) at frequency f by linear interpolation in (log f, y) between
    the bracketing points; None when f is outside."""
    import math
    pts = sorted(points, key=lambda p: p['x_value'])
    lf = math.log10(f)
    for p, q in zip(pts[:-1], pts[1:]):
        a, b = math.log10(p['x_value']), math.log10(q['x_value'])
        if a <= lf <= b and b > a:
            t = (lf - a) / (b - a)
            return (1 - t) * p['y'] + t * q['y']
    return None


def reading_b6(dig) -> dict:
    import math
    panel = _panel(dig, 'tm2315_fig04')
    s30 = _set(panel, 'vf030')
    s095 = _set(panel, 'vf0095')
    ux = max(s30['reading']['uncertainty']['x'], s095['reading']['uncertainty']['x'])
    target = (0.30 / 0.095) ** 2
    out = {}
    for tag, only in (('all', False), ('unflagged', True)):
        a_pts = _pts(s30, only)
        b_pts = _pts(s095, only)
        pairs = []
        for p in sorted(a_pts, key=lambda p: p['x_value']):
            if not (B6_BAND[0] <= p['x_value'] <= B6_BAND[1]):
                continue
            q = min(b_pts, key=lambda q: abs(q['x'] - p['x']))
            if abs(q['x'] - p['x']) <= 2.0 * ux:
                pairs.append(dict(f=p['x_value'], f_other=q['x_value'],
                                  ratio=10.0 ** (p['y'] - q['y'])))
        logs = [math.log10(r['ratio']) for r in pairs]
        falls = {}
        for sid, pts in (('vf030', a_pts), ('vf0095', b_pts)):
            y0 = _interp_log(pts, B6_FALL[0])
            y1 = _interp_log(pts, B6_FALL[1])
            falls[sid] = (y0 - y1) if (y0 is not None and y1 is not None) else None
        out[tag] = dict(pairs=pairs, n_pairs=len(pairs),
                        geometric_mean_ratio=10.0 ** (sum(logs) / len(logs)) if logs else None,
                        fall_decades_0p2_to_1=falls)
    return dict(square_of_void_ratio=target, pair_rule='nearest 0.095 % symbol in log f within 2 u_f',
                fall_rule='interpolation in (log f, log PSD) between bracketing symbols',
                printed_fall=dict(measured='about one decade', calculated_white='about three decades',
                                  locator='[2315] p. 15'), readings=out)


def reading_b7(dig, cfg, items) -> dict:
    panel = _panel(dig, 'tm2318_fig03a')
    curve = _curve(panel, 'calculated')
    node = next((n for n in curve['reading']['nodes'] if abs(n['node'] - 0.025) < 1e-15), None)
    if node is None or node.get('missing'):
        raise UsageError('Fig. 3a has no curve node at 0.025 cps')
    t4 = _table(cfg, 'tm2318_table4')[B7_FREQUENCY]
    a_v = abs(_fnum(_val(items, 'tm2315_p4_void_reactivity'))) / 100.0
    vf_ref = _fnum(_val(items, 'tm2318_p40_vf_ref'))
    models = {}
    for m in MODELS:
        g = _fnum(t4[f'model_{m}'])
        drdp = g / node['y_value']
        models[m] = dict(G_calc=t4[f'model_{m}'], drho_dP_per_psi=drdp,
                         P_equivalent_psia=a_v * vf_ref / drdp)
    sym = _nearest(_set(panel, 'experimental')['points'], 0.025)
    return dict(curve_node_0p025=dict(G_N_rho=node['y_value'], ambiguous=node['ambiguous'],
                                      u_decades=curve['reading']['uncertainty']['y']),
                void_coefficient_per_vol_pct=a_v, VF_ref_vol_pct=vf_ref, models=models,
                beside_P_bowl_psia=P_BOWL_PSIA,
                beside_note='19.696 psia = 5 psig + 1 atm, a stand-in (card C, G5), not printed',
                symbol_nearest_0p025=dict(f=sym['x_value'], G=sym['y_value'],
                                          ambiguous=sym['ambiguous'],
                                          over_curve_node=sym['y_value'] / node['y_value']))


def reading_b8(dig, items, b5) -> dict:
    panel = _panel(dig, 'tm2318_fig09')
    a = _nearest(_set(panel, 'a_with')['points'], B8_FREQUENCY)
    b = _nearest(_set(panel, 'b_without')['points'], B8_FREQUENCY)
    diff = a['y_value'] - b['y_value']
    eq49 = _fnum(_val(items, 'tm2318_p33_npsd_eq49'))
    out = dict(A=dict(f=a['x_value'], npsd=a['y_value'], ambiguous=a['ambiguous']),
               B=dict(f=b['x_value'], npsd=b['y_value'], ambiguous=b['ambiguous']),
               A_minus_B=diff, eq49_printed=_val(items, 'tm2318_p33_npsd_eq49'),
               eq49_over_difference_cps=eq49 / diff if diff > 0 else None,
               beside_bandwidth=B8_BANDWIDTH)
    means = {}
    for tag, only in (('all', False), ('unflagged', True)):
        pts = [p for p in _pts(_set(panel, 'b_without'), only)
               if B8_BAND[0] <= p['x_value'] <= B8_BAND[1]]
        means[tag] = dict(n=len(pts), mean=(sum(p['y_value'] for p in pts) / len(pts)) if pts else None)
    out['curve_B_mean_0p5_to_2'] = means
    spectra = (b5['npsd_bar_fig8'].get('spectra') or {})
    vals = [v['npsd_bar'] for v in spectra.values() if v.get('available')]
    out['B5_minimum'] = min(vals) if len(vals) == len(spectra) and vals else None
    if out['B5_minimum'] is None:
        out['B5_minimum_unavailable'] = (b5['npsd_bar_fig8'].get('reason')
                                         or 'a Fig. 8 spectrum has an ambiguous bin in 4..17')
    allv = [v.get('npsd_bar_all_stored_bins') for v in spectra.values()]
    allv = [v for v in allv if v is not None]
    out['B5_minimum_all_stored_bins'] = min(allv) if allv and len(allv) == len(spectra) else None
    fits = {}
    for iid in ('tm2315_p27_fit_v0_0', 'tm2315_p27_fit_v0_0p1'):
        alpha = _fnum(_val(items, iid))
        for v in B8_VOIDS:
            val = alpha * float(Fraction(v)) ** 2
            m = means['all']['mean']
            fits[f'{_val(items, iid)} V^2 at V = {v}'] = dict(
                value=val, curve_B_mean_over_value=(m / val) if m else None)
    out['fits_at_report_voids'] = fits
    m = means['all']['mean']
    for key in ('B5_minimum', 'B5_minimum_all_stored_bins'):
        out[f'curve_B_mean_over_{key}'] = (m / out[key]) if (m and out[key]) else None
    out['sidedness'] = ('neither report states the sidedness of NPSD; a one-sided and a two-sided '
                        'density of the same record differ by a factor of 2')
    return out


def reading_f11(dig, cfg, items) -> dict:
    """F11 (owner ruling 2026-11-13): [2318] Fig. 11 value points against Tables
    1-3 and the analog value; points marked exclude_from_refits are left out of
    the summary and shown also against the swapped analog/CABS labels."""
    import math
    panel = _panel(dig, 'tm2318_fig11')
    table = {}
    for scheme, tid in SCHEME_TABLE.items():
        for f, row in _table(cfg, tid).items():
            table[(scheme, f)] = row['G']
    table[('analog', '0.025')] = _val(items, 'tm2318_p33_g_analog')
    swap = {'analog': 'cabs', 'cabs': 'analog'}
    rows, excluded = [], []
    for ps in panel['point_sets']:
        u = ps['reading']['uncertainty']['y']
        for p in ps['points']:
            if p.get('role', ps.get('role')) != 'value':
                continue
            scheme = p.get('scheme', ps.get('scheme'))
            f = p['frequency_cps']
            t = table.get((scheme, f))
            rec = dict(set=ps['id'], index=p['index'], scheme=scheme, frequency_cps=f,
                       G_read=p['y_value'], G_table=t, ambiguous=p['ambiguous'])
            if t is not None:
                rec['distance_u'] = abs(p['y'] - math.log10(_fnum(t))) / u
            if p.get('exclude_from_refits'):
                ts = table.get((swap.get(scheme, scheme), f))
                rec['exclude_from_refits'] = p['exclude_from_refits']
                rec['swapped_label'] = swap.get(scheme)
                rec['distance_u_swapped'] = (abs(p['y'] - math.log10(_fnum(ts))) / u
                                             if ts is not None else None)
                excluded.append(rec)
            else:
                rows.append(rec)
    return dict(rule='|log10 G_read - log10 G_table| / u_y; u_y the set reading uncertainty',
                value_points=rows, n_value_points=len(rows),
                n_within_2u=sum(r.get('distance_u', 99) <= 2.0 for r in rows),
                excluded=excluded,
                note='DG-4 stays failed on the excluded dots (arrows as printed); B1-B8 use no '
                     'Fig. 11 value')


def compute_rb(dig, loaded) -> dict:
    cfg, items = loaded['cfg'], loaded['items']
    try:
        b5 = reading_b5(dig, items)
        out = dict(B1=reading_b1(dig, items), B2=reading_b2(dig, items), B3=reading_b3(dig, items),
                   B4=reading_b4(dig, items), B5=b5, B6=reading_b6(dig),
                   B7=reading_b7(dig, cfg, items), B8=reading_b8(dig, items, b5),
                   F11=reading_f11(dig, cfg, items))
    except (KeyError, IndexError, ValueError, ZeroDivisionError) as exc:
        raise UsageError(f'refit refused an input: {exc!r}') from exc
    return out


def refit_command(args) -> int:
    out = _fresh_output(args.output_dir)
    loaded = load_printed(args.config)
    sources = check_sources(loaded['cfg'], args.sources_dir)
    dig = load_digitized(args.digitized_dir)
    _pin_check(dig, loaded['cfg'])
    readings = compute_rb(dig, loaded)
    ident = tree_identity()
    script = Path(__file__).resolve()
    body = dict(schema=RB_SCHEMA, task=RB_TASK,
                config=dict(path=loaded['path'], sha256=loaded['sha256']),
                digitized={fid: rec['sha256'] for fid, rec in dig.items()},
                stand_ins=dict(P_bowl_psia=P_BOWL_PSIA,
                               note='bowl pressure 5 psig + 1 atm (card C, G5); used only beside '
                                    'B7'),
                readings=readings)
    try:
        raw = (json.dumps(body, indent=1, sort_keys=True, ensure_ascii=False,
                          allow_nan=False) + '\n').encode()
    except ValueError as exc:     # a NaN or an infinity left in a reading: no record
        raise UsageError(f'refit reading not finite: {exc}') from exc
    out.mkdir(parents=True, exist_ok=False)
    (out / 'readings.json').write_bytes(raw)
    manifest = dict(
        schema=RB_SCHEMA, task=RB_TASK, subcommand='refit', created_utc=_now(),
        config=dict(path=loaded['path'], sha256=loaded['sha256'], format=loaded['cfg']['format']),
        digitized=dict(directory=_scrub(str(args.digitized_dir)),
                       files={fid: rec['sha256'] for fid, rec in dig.items()}),
        sources=sources, commit=ident['commit'], tree=ident['tree'], dirty=ident['dirty'],
        dirty_paths=ident['dirty_paths'],
        script=dict(path=_scrub(str(script)), sha256=_sha256_file(script)),
        msrnoise_model_values_seen=False, python=platform.python_version(),
        artifacts={'readings.json': _sha256_bytes(raw)})
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, sort_keys=True,
                                                  ensure_ascii=False) + '\n')
    print(f'record: {_scrub(str(out))}')
    return 0


# ===========================================================================
# phase RC: the msrnoise estimate (level c)
# ===========================================================================
RC_SCHEMA = 'msrnoise.void.msre_replication.rc'
RC_TASK = 'TASK-20261025-07 RC'
MODEL_FORMAT = 'msrnoise-msre-void-model/1'
DEFAULT_MODEL = 'configs/void/msre_void_model.yaml'
RC_FUEL = '235U'
RC_MESH = 4096                       # mesh of record (card H; P5c's)
RC_MESH_HALF = 2048                  # V-C5 only
RC_POWERS_MW = (0.0, 5.0)
RC_RTS = (0.0, 0.5, 1.0)
RC_SENS = (5.0, 0.5)                 # R7: power (MW), r_T
RC_A_V = 0.18                        # dk/k per unit void fraction (G4, |-0.18| % per vol %)
RC_P0_PSIA = P_BOWL_PSIA             # 19.696 psia (G5)
RC_WIRING_V = (6.4e-4, 2.3e-4, 4.5e-4)   # V-C8 void fractions
RC_PSD_WIRING = 1.0                  # psi^2/Hz, a unit pressure PSD (wiring only; R5 inverts)
RC_F1_HARMONICS = (1, 2, 3, 4, 5, 6)
RC_BIN_D = Fraction(15, 128)         # [2315] Fig. 8 bin width (cps)
RC_F2_BINS = (4, 17)
RC_F5_BINS = (1, 3)
RC_F3 = ('0.2', '0.3', '0.5', '0.7', '1', '1.5', '2', '3', '4')
RC_NORM_CPS = 1.0                    # R6 normalization frequency
RC_FALL = (0.2, 1.0)                 # R6 fall (cps)
RC_R6_BINS = (1, 17)
RC_BAND_WIDTH_CPS = 1.5              # 2.0 - 0.5 cps ([2315] p. 16)
VC3_TOL = 1.0e-6
VC4_TOL = 1.0e-10
VC5_TOL = 2.0e-2
VC6_TOL = 2.0e-2
VC6_FROM = 1.0e-2                    # rad/s, as run_v6 (P5c V6_FROM)
VC7_X = 5.0e-2
VC8_TOL = 1.0e-14
OVERLAP_RTOL = 1.0e-9
BRACKET_VOL_PCT = (0.023, 0.045)     # [2318] p. 42
PRESSURE_BRACKET_PSI = (0.01, 0.05)  # [2315] p. 15
WORD_R2_ALL = "inside the reports' bracket"
WORD_R2_SOME = 'partly inside'
WORD_R5_IN = 'inside the printed 0.01 to 0.05 psi'
WORD_CONSISTENT = 'consistent'
WORD_NOT_CONSISTENT = 'not consistent'
WORD_FEEDBACK = 'depends on unresolved feedback'
UNAVAILABLE = 'unavailable'
P5C_MODULE = 'msre_feedback_compare_rc'
RC_SIX_THREAD_VARS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                      'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS')
_MODEL_KEYS = {
    None: {'format', 'name', 'description', 'model', 'printed', 'digitized', 'void',
           'frequencies'},
    'model': {'config', 'config_sha256', 'script', 'script_sha256', 'mesh_cells',
              'mesh_cells_half', 'powers_MW', 'loop_return_fractions_T', 'input',
              'sensitivity_power_MW', 'sensitivity_r_T'},
    'printed': {'path', 'sha256'},
    'digitized': {'directory', 'sha256'},
    'void': {'model', 'void_coefficient_per_unit_void_fraction', 'void_coefficient_item',
             'void_coefficient_note', 'pressure_psia', 'pressure_note', 'vf_ref_item',
             'wiring_void_fractions'},
    'frequencies': {'f1', 'f2', 'f2_pre_ruling', 'f5', 'f3', 'f4', 'note'},
}
_RC_FIXED = {
    ('model', 'config'): 'configs/feedback/msre_235u.yaml',
    ('model', 'script'): 'scripts/msre_feedback_compare.py',
    ('model', 'mesh_cells'): RC_MESH,
    ('model', 'mesh_cells_half'): RC_MESH_HALF,
    ('model', 'powers_MW'): list(RC_POWERS_MW),
    ('model', 'loop_return_fractions_T'): list(RC_RTS),
    ('model', 'input'): 'absorption',
    ('model', 'sensitivity_power_MW'): RC_SENS[0],
    ('model', 'sensitivity_r_T'): RC_SENS[1],
    ('printed', 'path'): DEFAULT_PRINTED,
    ('digitized', 'directory'): DEFAULT_DIGITIZED,
    ('void', 'model'): 'M-C1',
    ('void', 'void_coefficient_per_unit_void_fraction'): RC_A_V,
    ('void', 'void_coefficient_item'): 'tm2315_p4_void_reactivity',
    ('void', 'pressure_psia'): RC_P0_PSIA,
    ('void', 'vf_ref_item'): 'tm2318_p40_vf_ref',
    ('void', 'wiring_void_fractions'): list(RC_WIRING_V),
    ('frequencies', 'f1'): {'base_cps': '0.025', 'harmonics': list(RC_F1_HARMONICS)},
    ('frequencies', 'f2'): {'bin_width_cps': '15/128', 'bins': list(RC_F2_BINS),
                            'center': 'k d'},
    ('frequencies', 'f2_pre_ruling'): {'bin_width_cps': '15/128', 'bins': list(RC_F2_BINS),
                                       'center': '(k + 1/2) d'},
    ('frequencies', 'f5'): {'bin_width_cps': '15/128', 'bins': list(RC_F5_BINS),
                            'center': 'k d'},
    ('frequencies', 'f3'): list(RC_F3),
    ('frequencies', 'f4'): {'figure': 'tm2318_fig03a', 'curve': 'calculated',
                            'point_set': 'experimental'},
}


def _hex64(v, where):
    if not (isinstance(v, str) and re.fullmatch(r'[0-9a-f]{64}', v)):
        raise UsageError(f'{where} must be 64 lowercase hex digits')
    return v


def load_model(path) -> dict:
    """The RC model config (format msrnoise-msre-void-model/1): unknown and
    missing keys refused, every setting equal to the card's (section H)."""
    p = Path(path)
    if not p.is_absolute():
        p = (_REPO / p) if not p.exists() else p.resolve()
    try:
        raw = p.read_bytes()
        cfg = yaml.safe_load(raw)
    except (OSError, yaml.YAMLError) as exc:
        raise UsageError(f'model config {_scrub(str(path))}: unreadable: {exc}') from exc
    for where, req in _MODEL_KEYS.items():
        obj = cfg if where is None else (cfg or {}).get(where)
        _keys(obj, where or 'model config', req)
    if cfg['format'] != MODEL_FORMAT:
        raise UsageError(f'model config format must be {MODEL_FORMAT!r}')
    for k in ('name', 'description'):
        _text(cfg[k], k)
    for (sec, key), want in _RC_FIXED.items():
        got = cfg[sec][key]
        if isinstance(want, float) and not isinstance(got, bool) and isinstance(got, (int, float)):
            ok = float(got) == want
        else:
            ok = got == want
        if not ok:
            raise UsageError(f'model config {sec}.{key} must be {want!r} (card section H), '
                             f'got {got!r}')
    _hex64(cfg['model']['config_sha256'], 'model.config_sha256')
    _hex64(cfg['model']['script_sha256'], 'model.script_sha256')
    _hex64(cfg['printed']['sha256'], 'printed.sha256')
    dsha = cfg['digitized']['sha256']
    if not isinstance(dsha, dict) or set(dsha) != set(DIGITIZED_IDS):
        raise UsageError(f'digitized.sha256 must pin exactly {list(DIGITIZED_IDS)}')
    for fid, v in dsha.items():
        _hex64(v, f'digitized.sha256.{fid}')
    for k in ('void_coefficient_note', 'pressure_note'):
        _text(cfg['void'][k], f'void.{k}')
    _text(cfg['frequencies']['note'], 'frequencies.note')
    try:
        rel = p.resolve().relative_to(_REPO.resolve()).as_posix()
    except ValueError:
        rel = None
    return dict(cfg=cfg, sha256=_sha256_bytes(raw), path=rel or _scrub(str(p)), abspath=str(p))


def _p5c():
    """The P5c script loaded by path (unedited; registered by name so that
    its dataclasses pickle)."""
    mod = sys.modules.get(P5C_MODULE)
    if mod is not None:
        return mod
    import importlib.util
    path = _REPO / 'scripts' / 'msre_feedback_compare.py'
    spec = importlib.util.spec_from_file_location(P5C_MODULE, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[P5C_MODULE] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(P5C_MODULE, None)
        raise
    return mod


def rc_sources(model: dict, inputs_dir=None) -> dict:
    """Paths and sha256 of every pinned input (V-C1). With ``inputs_dir`` the
    model config of P5c, the transcription and the digitized YAMLs are read
    from the shipped copies (msre_235u.yaml, msre_printed.yaml,
    msre_digitized/); the P5c script always from the tree."""
    cfg = model['cfg']
    if inputs_dir is None:
        paths = dict(model_config=_REPO / cfg['model']['config'],
                     printed=_REPO / cfg['printed']['path'],
                     digitized=_REPO / cfg['digitized']['directory'])
    else:
        d = Path(inputs_dir)
        paths = dict(model_config=d / 'msre_235u.yaml', printed=d / 'msre_printed.yaml',
                     digitized=d / 'msre_digitized')
    paths['script'] = _REPO / cfg['model']['script']
    found = {}
    for key in ('model_config', 'printed', 'script'):
        try:
            found[key] = _sha256_file(paths[key])
        except OSError as exc:
            raise UsageError(f'pinned input {key} unreadable: {exc}') from exc
    dig = {}
    for fid in DIGITIZED_IDS:
        try:
            dig[fid] = _sha256_file(paths['digitized'] / f'{fid}.yaml')
        except OSError as exc:
            raise UsageError(f'pinned digitized {fid} unreadable: {exc}') from exc
    want = dict(model_config=cfg['model']['config_sha256'], printed=cfg['printed']['sha256'],
                script=cfg['model']['script_sha256'])
    mismatched = [k for k in want if found[k] != want[k]]
    mismatched += [f'digitized.{fid}' for fid in DIGITIZED_IDS
                   if dig[fid] != cfg['digitized']['sha256'][fid]]
    return dict(paths={k: str(v) for k, v in paths.items()},
                sha256=dict(found, digitized=dig), mismatched=mismatched)


def _rc_pins(model: dict, src: dict) -> dict:
    """The deterministic pins a unit manifest carries (names from the model
    config, values from the files read)."""
    cfg = model['cfg']
    return dict(model_config=dict(path=DEFAULT_MODEL, sha256=model['sha256']),
                p5c_config=dict(path=cfg['model']['config'], sha256=src['sha256']['model_config']),
                p5c_script=dict(path=cfg['model']['script'], sha256=src['sha256']['script']),
                printed=dict(path=cfg['printed']['path'], sha256=src['sha256']['printed']),
                digitized=dict(directory=cfg['digitized']['directory'],
                               sha256=dict(src['sha256']['digitized'])))


def rc_grid(dig: dict) -> dict:
    """The frequency sets (cps) and the one unique sorted grid."""
    sets = {}
    sets['F1'] = [float(F0 * n) for n in RC_F1_HARMONICS]
    sets['F2'] = [float(RC_BIN_D * k) for k in range(RC_F2_BINS[0], RC_F2_BINS[1] + 1)]
    sets['F2L'] = [float(RC_BIN_D * (2 * k + 1) / 2)
                   for k in range(RC_F2_BINS[0], RC_F2_BINS[1] + 1)]
    sets['F5'] = [float(RC_BIN_D * k) for k in range(RC_F5_BINS[0], RC_F5_BINS[1] + 1)]
    sets['F3'] = [float(Fraction(t)) for t in RC_F3]
    panel = _panel(dig, 'tm2318_fig03a')
    nodes = [n for n in _curve(panel, 'calculated')['reading']['nodes'] if not n.get('missing')]
    sets['F4n'] = [float(Fraction(repr(float(n['node'])))) for n in nodes]
    sets['F4s'] = [float(p['x_value']) for p in _set(panel, 'experimental')['points']]
    f = sorted({x for v in sets.values() for x in v})
    if any(not (x > 0 and math.isfinite(x)) for x in f):
        raise UsageError('a grid frequency is not finite and positive')
    return dict(sets=sets, f_hz=f, index={x: i for i, x in enumerate(f)})


def rc_plan(M: int = RC_MESH) -> list:
    """The 13 units of the RC model run (fixed order)."""
    units = []
    for n in (M, M // 2):
        units.append(dict(id=f'sys__N{n}', kind='sys', n=n, power_MW=None, r_T=None,
                          mode='absorption', channels='primary'))
        units.append(dict(id=f'ker__P0__N{n}', kind='ker', n=n, power_MW=0.0, r_T=None,
                          mode='absorption', channels='primary'))
        for r in RC_RTS:
            units.append(dict(id=f'ker__P5__rT{_rt_id(r)}__N{n}', kind='ker', n=n, power_MW=5.0,
                              r_T=r, mode='absorption', channels='primary'))
    units.append(dict(id=f'v6__N{M}', kind='v6', n=M, power_MW=0.0, r_T=None, mode='absorption',
                      channels='primary'))
    units.append(dict(id=f's4__P5__rT0p5__N{M}', kind='ker', n=M, power_MW=RC_SENS[0],
                      r_T=RC_SENS[1], mode='fission', channels='primary'))
    units.append(dict(id=f's3__P5__rT0p5__N{M}', kind='ker', n=M, power_MW=RC_SENS[0],
                      r_T=RC_SENS[1], mode='absorption', channels='s3'))
    return units


def _rt_id(r) -> str:
    return format(float(r), '.10g').replace('.', 'p')


def chunk_units(units: list, spec: str) -> tuple[list, int, int]:
    """``i/N``: the i-th (0-based) of N contiguous blocks, sizes differing by
    at most 1 (the gateway's driver convention)."""
    m = re.fullmatch(r'(\d+)/(\d+)', str(spec or ''))
    if not m:
        raise UsageError(f'--chunk must be i/N, got {spec!r}')
    i, N = int(m.group(1)), int(m.group(2))
    if not (N >= 1 and 0 <= i < N):
        raise UsageError(f'--chunk {spec}: need N >= 1 and 0 <= i < N')
    q, r = divmod(len(units), N)
    start = i * q + min(i, r)
    size = q + (1 if i < r else 0)
    return units[start:start + size], i, N


_RC_STATE: dict = {}


def _rc_init(state):
    _RC_STATE.clear()
    _RC_STATE.update(state)


def _rc_mc_unit(MC, u: dict):
    series = dict(sys='sys', v6='v6', ker='m1')[u['kind']]
    rid = u['id']
    return MC.Unit(rid, u['kind'], series, RC_FUEL, int(u['n']), 'M', power_MW=u['power_MW'],
                   r_T=u['r_T'], channels=u['channels'], mode=u['mode'])


def _rc_sys(MC, u, st) -> dict:
    """V-C2 (the critical system and its static reference were built: the
    library's refusals stand) and V-C3 (rho_A at delta and delta/2)."""
    import numpy as np
    built = st['systems'][(RC_FUEL, u['n'], None)]
    system = built['system']
    sa = float(system.group_values('sigma_a')[0])
    r1 = MC.rho_absorption(system, MC.DELTA_REL * sa)
    r2 = MC.rho_absorption(system, 0.5 * MC.DELTA_REL * sa)
    rel = abs(r2['rho_A'] / r1['rho_A'] - 1.0)
    dm = built['derived']
    return dict(rho_A=r1['rho_A'], rho_A_half=r2['rho_A'], rho_A_rel_diff=rel,
                k0=r1['k0'], k_plus=r1['k_plus'], k_minus=r1['k_minus'],
                k_plus_half=r2['k_plus'], k_minus_half=r2['k_minus'],
                delta=r1['delta'], critical_sigma_a=sa,
                static_sigma_a=built['static']['sigma_a'],
                sigma_a_equal=bool(sa == built['static']['sigma_a']),
                static_imag_rel=built['static']['imag_rel'],
                root_bracket=np.asarray(built['static']['root_bracket'], dtype=float),
                u_cm_s=dm['u_cm_s'], length_cm=dm['length_cm'],
                VC2_pass=True, VC3_pass=bool(rel <= VC3_TOL))


def _rc_execute(u: dict) -> dict:
    import time as _time
    t0 = _time.perf_counter()
    try:
        import numpy as np
        MC = _p5c()
        st = _RC_STATE
        f = np.asarray(st['f_hz'], dtype=float)
        omega = 2.0 * math.pi * f
        notes = {}
        if u['kind'] == 'sys':
            arrays = _rc_sys(MC, u, st)
        else:
            mu = _rc_mc_unit(MC, u)
            mst = dict(systems=st['systems'], rho=st['rho'],
                       grids={u['id']: (omega, np.ones(omega.size, dtype=bool))})
            if u['kind'] == 'ker':
                arrays, _ = MC.run_ker(mu, mst)
                be = float(np.max(arrays['backward_error']))
                bt = float(np.max(arrays['thermal_backward_error']))
                arrays['VC4_pass'] = bool(be <= VC4_TOL and bt <= VC4_TOL)
            else:
                arrays, rec = MC.run_v6(mu, mst)
                rel = np.asarray(arrays['rel_err'])
                refused = np.asarray(arrays['refused'], dtype=bool)
                judged = np.asarray(arrays['judged'], dtype=bool)
                bad = ~refused & ~(rel <= VC6_TOL)
                arrays['VC6_failed'] = judged & bad
                arrays['VC6_excluded'] = (~judged) & bad
                arrays['unavailable'] = refused | arrays['VC6_excluded']
                arrays['VC6_pass'] = bool(not arrays['VC6_failed'].any())
                notes['refusals'] = rec['V6']['refusals']
            arrays['f_hz'] = f
        return dict(status='ok', unit=u, arrays=arrays, notes=notes,
                    wall_s=_time.perf_counter() - t0)
    except Exception:
        return dict(status='error', unit=u, error=_scrub(traceback.format_exc()),
                    wall_s=_time.perf_counter() - t0)


def _rc_failed(arrays: dict) -> list:
    return [k[:-5] for k in ('VC2_pass', 'VC3_pass', 'VC4_pass', 'VC6_pass')
            if k in arrays and not bool(arrays[k])]


def _rc_publish(out: Path, res: dict, base: dict) -> None:
    """``<out>/<unit id>/result.npz`` (uncompressed, numeric) then
    ``manifest.json`` (deterministic: no time, host or computed float)."""
    import numpy as np
    u = res['unit']
    dest = out / u['id']
    if dest.exists():
        raise UsageError(f'unit directory exists (append-only): {u["id"]}')
    dest.mkdir(parents=True)
    keys = []
    if res['status'] == 'ok':
        arrays = {}
        for k, v in res['arrays'].items():
            a = np.asarray(v)
            if a.dtype.kind not in 'biufc':
                raise RuntimeError(f'npz member {k} of {u["id"]} is not numeric ({a.dtype})')
            arrays[k] = a
        np.savez(dest / 'result.npz', **arrays)
        keys = sorted(arrays)
    meta = dict(record='rc-model-unit', schema=RC_SCHEMA, task=RC_TASK, unit=u,
                status=res['status'], npz_keys=keys, **base,
                criteria=dict(VC3_tol=VC3_TOL, VC4_tol=VC4_TOL, VC6_tol=VC6_TOL,
                              VC6_judged_from_rad_s=VC6_FROM))
    if res['status'] != 'ok':
        meta['error'] = res['error']
    (dest / 'manifest.json').write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n',
                                        encoding='utf-8')


def _rc_out_dir(path) -> Path:
    """Fresh under 00runs/, or the gateway's {out} (NOISEDT_GW_OUT; may exist
    if empty)."""
    p = Path(path).resolve()
    gw = os.environ.get('NOISEDT_GW_OUT')
    if gw and Path(gw).resolve() == p:
        if p.exists() and any(p.iterdir()):
            raise UsageError('the gateway output directory is not empty')
        p.mkdir(parents=True, exist_ok=True)
        return p
    return _fresh_output(p)


def model_command(args) -> int:
    sys.dont_write_bytecode = True
    label = os.environ.get('NOISEDT_GW_WORKER_LABEL') or args.host_label
    if args.host_label and os.environ.get('NOISEDT_GW_WORKER_LABEL') and \
            args.host_label != os.environ['NOISEDT_GW_WORKER_LABEL']:
        raise UsageError('--host-label differs from NOISEDT_GW_WORKER_LABEL')
    MC = _p5c()
    try:
        label = MC.check_host_label(label)
    except MC.UsageError as exc:
        raise UsageError(str(exc)) from exc
    model = load_model(args.config)
    src = rc_sources(model, args.inputs_dir)
    if src['mismatched']:
        raise UsageError(f'pinned inputs differ (V-C1): {src["mismatched"]}')
    smoke = args.cells is not None
    if smoke:
        if args.cells < 16 or args.cells % 4:
            raise UsageError('--cells must be a multiple of 4, >= 16')
        M = int(args.cells)
    else:
        M = RC_MESH
    imported = MC._import_record()
    if not smoke and not imported['msrnoise_from_tree_src']:
        raise UsageError("a run of record needs msrnoise imported from the tree's src/")
    units = rc_plan(M)
    plan_count = len(units)     # the gateway's gather: the plan length in every chunk
    if args.chunk is not None:
        units, ci, cn = chunk_units(units, args.chunk)
    else:
        ci, cn = 0, 1
    procs = (args.procs if args.procs is not None
             else int(os.environ.get('NOISEDT_GW_PROCS') or 1))
    if procs < 1:
        raise UsageError('--procs must be >= 1')
    out = _rc_out_dir(args.output_dir)
    ident = tree_identity()
    t_start = _now()
    import time as _time
    t0 = _time.perf_counter()
    lc = MC.load_config(src['paths']['model_config'])
    dig = load_digitized(src['paths']['digitized'])
    grid = rc_grid(dig)
    systems, rho = {}, {}
    for n in sorted({u['n'] for u in units}, reverse=True):
        built = MC.build_flowing(lc['cfg'], n)
        systems[(RC_FUEL, n, None)] = built
        sa = float(built['system'].group_values('sigma_a')[0])
        rho[(RC_FUEL, n, None)] = MC.rho_absorption(built['system'], MC.DELTA_REL * sa)['rho_A']
    state = dict(systems=systems, rho=rho, f_hz=grid['f_hz'])
    prep_s = _time.perf_counter() - t0
    script = Path(__file__).resolve()
    base = dict(pins=_rc_pins(model, src), commit=ident['commit'], tree=ident['tree'],
                script=dict(path='scripts/msre_void_replication.py',
                            sha256=_sha256_file(script)),
                mesh_M=M, smoke=smoke, grid_size=len(grid['f_hz']))
    runs, code = [], 0
    if procs == 1 or len(units) <= 1:
        _rc_init(state)
        results = (_rc_execute(u) for u in units)
        pool = None
    else:
        import multiprocessing as mp
        pool = mp.get_context('spawn').Pool(min(procs, len(units)), initializer=_rc_init,
                                            initargs=(state,))
        results = pool.imap_unordered(_rc_execute, units, chunksize=1)
    try:
        for res in results:
            _rc_publish(out, res, base)
            entry = dict(unit=res['unit']['id'], status=res['status'], wall_s=res['wall_s'])
            if res['status'] == 'ok':
                failed = _rc_failed(res['arrays'])
                entry['failed'] = failed
                entry.update(res.get('notes') or {})
                if failed:
                    code = max(code, 1)
            else:
                entry['error'] = res['error']
                code = 2
            runs.append(entry)
            print(f'{res["unit"]["id"]} {res["status"]} '
                  f'{",".join(entry.get("failed") or []) or "-"} {res["wall_s"]:.1f}s', flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    from msrnoise import time_domain as _td
    h5 = MC._h5_status(lc['cfg'])
    if h5['status'] not in MC.H5_ACCEPTED_STATUSES:
        code = max(code, 1)
    driver = dict(record='rc-model-driver', schema=RC_SCHEMA, task=RC_TASK,
                  units=[u['id'] for u in units], unit_count=plan_count,
                  chunk=f'{ci}/{cn}', host_label=label, procs=procs,
                  **_blas_kernel_fields(),
                  environment=_td.environment(), commit=ident['commit'], tree=ident['tree'],
                  tree_dirty=ident['dirty'], dirty_paths=ident['dirty_paths'],
                  inputs=('shipped' if args.inputs_dir else 'tree'), pins=base['pins'],
                  endf_h5=h5, smoke=smoke, mesh_M=M, **imported,
                  started_utc=t_start, finished_utc=_now(), prepare_s=prep_s,
                  wall_s=_time.perf_counter() - t0,
                  runs=sorted(runs, key=lambda r: r['unit']), exit_code=code)
    (out / 'chunk-driver.json').write_text(json.dumps(driver, indent=1, sort_keys=True,
                                                      default=str) + '\n', encoding='utf-8')
    return code


# ---------------------------------------------------------------------------
# summary: V-C1..V-C9 and the readings R1..R7
# ---------------------------------------------------------------------------
def _rc_load_runs(directory) -> dict:
    import numpy as np
    d = Path(directory)
    if not d.is_dir():
        raise UsageError(f'run directory not found: {_scrub(str(d))}')
    runs = {}
    for sub in sorted(p for p in d.iterdir() if p.is_dir()):
        mf = sub / 'manifest.json'
        if not mf.is_file():
            continue
        meta = json.loads(mf.read_text(encoding='utf-8'))
        if meta.get('record') != 'rc-model-unit':
            continue
        arrays = None
        uid = meta['unit']['id']
        if uid in runs:
            raise UsageError(f'unit {uid} appears twice in {_scrub(str(d))} '
                             f'(second copy in {sub.name})')
        if (sub / 'result.npz').is_file():
            with np.load(sub / 'result.npz', allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
        runs[uid] = dict(meta=meta, arrays=arrays, manifest_sha256=_sha256_file(mf))
    if not runs:
        raise UsageError(f'no RC unit in {_scrub(str(d))}')
    return runs


def _rc_driver_record(path, runs_dir) -> dict | None:
    """The driver record: a chunk-driver.json, or a gateway chunk-manifest.json
    (its ``driver``, with the worker label, environment id and probed kernel)."""
    if path:
        p = Path(path)
    else:
        # an owl run has chunk-driver.json; a gathered copy the manifest beside its
        # units; a gateway chunk or overlap directory the manifest one level above outputs/
        d = Path(runs_dir)
        cands = [d / 'chunk-driver.json', d / 'chunk-manifest.json']
        if d.resolve().name == 'outputs':
            cands.append(d.resolve().parent / 'chunk-manifest.json')
        p = next((c for c in cands if c.is_file()), cands[0])
    if not p.is_file():
        return None
    rec = json.loads(p.read_text(encoding='utf-8'))
    if rec.get('record') == 'farm-chunk-manifest':
        drv = dict(rec.get('driver') or {})
        drv['gateway'] = dict(worker=rec.get('worker'), env_h8=rec.get('env_h8'),
                              kernel_asked=rec.get('kernel_asked'),
                              kernel_probed=rec.get('kernel_probed'), sha=rec.get('sha'),
                              tree=rec.get('tree'), job=rec.get('gateway_job_id'),
                              chunk_index=rec.get('chunk_index'), chunks=rec.get('chunks'))
        drv.setdefault('host_label', rec.get('worker'))
        drv['source'] = 'chunk-manifest.json'
        drv['source_sha256'] = _sha256_file(p)
        return drv
    rec['source'] = p.name
    rec['source_sha256'] = _sha256_file(p)
    return rec


def _fmt(x: float) -> str:
    return f'{x:.3g}'


def _bracket_word(values: list) -> dict:
    lo, hi = BRACKET_VOL_PCT
    ins = [v is not None and lo <= v <= hi for v in values]
    if any(v is None for v in values):
        return dict(words=UNAVAILABLE, x=None)
    if all(ins):
        return dict(words=WORD_R2_ALL, x=None)
    if any(ins):
        return dict(words=WORD_R2_SOME, x=None)
    xs = [lo / v if v < lo else v / hi for v in values]
    x = min(xs)
    return dict(words=f'outside by a factor {_fmt(x)}', x=x)


def _pressure_word(rms) -> dict:
    lo, hi = PRESSURE_BRACKET_PSI
    if rms is None:
        return dict(words=UNAVAILABLE, x=None)
    if lo <= rms <= hi:
        return dict(words=WORD_R5_IN, x=None)
    x = lo / rms if rms < lo else rms / hi
    return dict(words=f'outside by a factor {_fmt(x)}', x=x)


class _RC:
    """The arrays of one RC model run, indexed for the readings."""

    def __init__(self, runs, grid, M, unavailable):
        import numpy as np
        self.np = np
        self.grid = grid
        self.M = M
        self.unav = unavailable
        self.K = {}
        for rid, r in runs.items():
            u = r['meta']['unit']
            if u['kind'] == 'ker' and r['arrays'] is not None and int(u['n']) == M:
                key = (rid.split('__')[0], float(u['power_MW']),
                       None if u['r_T'] is None else float(u['r_T']))
                self.K[key] = np.asarray(r['arrays']['K_rho'])

    def k(self, series, P, rT):
        """K_rho of a unit, or None when the unit is missing or has no arrays
        (V-C9 fails; every reading that needs it is unavailable)."""
        return self.K.get((series, float(P), None if rT is None else float(rT)))

    def at(self, arr, f):
        i = self.grid['index'][f]
        return None if self.unav[i] else arr[i]


def rc_gp(K_rho, omega, V, *, a_V=RC_A_V, P0=RC_P0_PSIA, u_cm_s, L_cm) -> dict:
    """G_P = the detector entry of continuum_csd's K_aug (M-C1, h_inf =
    -a_V K_rho) at mean void fraction V, and the closed form (a_V V/P0) K_rho."""
    import numpy as np
    from msrnoise import void_noise
    cont = void_noise.void_continuum(mean_void_fraction=V, pressure_abs=P0,
                                     pressure_psd=RC_PSD_WIRING, salt_speed_cm_s=u_cm_s,
                                     core_length_cm=L_cm, pressure_unit='psi')
    h_inf = (-a_V * np.asarray(K_rho))[:, None]
    r = void_noise.continuum_csd(h_inf, None, cont, np.asarray(omega))
    return dict(K_aug=r['K_aug'][:, 1, 0], closed=(a_V * V / P0) * np.asarray(K_rho))


def _printed_g(cfg, items) -> list:
    """(scheme, frequency text, harmonic, |G|_exp text) of Tables 1-3 and the analog value."""
    rows = [('analog', '0.025', 1, _val(items, 'tm2318_p33_g_analog'))]
    for scheme in SCHEMES[1:]:
        for f, row in _table(cfg, SCHEME_TABLE[scheme]).items():
            rows.append((scheme, f, _harmonic(f), row['G']))
    return rows


def reading_r1(rc: _RC, gp_ref: dict, cfg, items, vf_ref: float) -> dict:
    out = {}
    rows = _printed_g(cfg, items)
    for rT in RC_RTS:
        gp = gp_ref.get(('ker', 5.0, rT))
        ents = []
        for scheme, ftxt, n, gtxt in rows:
            f = float(Fraction(ftxt))
            g = None if gp is None else rc.at(gp, f)
            if g is None:
                ents.append(dict(scheme=scheme, frequency_cps=ftxt, harmonic=n, G_exp=gtxt,
                                 V_M=None, status=UNAVAILABLE))
                continue
            ents.append(dict(scheme=scheme, frequency_cps=ftxt, harmonic=n, G_exp=gtxt,
                             G_P_modulus=float(abs(g)), V_M=_fnum(gtxt) / float(abs(g)) * vf_ref))
        out[_rt_id(rT)] = ents
    return dict(formula='V_M = |G|_exp/|G_P(omega_n; VF_ref)| x VF_ref (vol %), Eq. (57) with '
                        'msrnoise and M-C1 as the model; 5 MW', VF_ref_vol_pct=vf_ref,
                by_r_T=out)


def _vm1(ents) -> float | None:
    vals = [e['V_M'] for e in ents if e['harmonic'] == 1]
    if len(vals) != len(SCHEMES) or any(v is None for v in vals):
        return None
    return sum(vals) / len(vals)


def reading_r2(r1: dict, b7: dict) -> dict:
    vm1 = {k: _vm1(v) for k, v in r1['by_r_T'].items()}
    w = _bracket_word([vm1[_rt_id(r)] for r in RC_RTS])
    pressures = {k: (None if v is None else dict(P_model_A_psia=RC_P0_PSIA * BRACKET_VOL_PCT[1] / v,
                                                  P_model_B_psia=RC_P0_PSIA * BRACKET_VOL_PCT[0] / v))
                 for k, v in vm1.items()}
    return dict(V_M1_vol_pct=vm1, words=w['words'], factor=w['x'],
                bracket_vol_pct=list(BRACKET_VOL_PCT),
                rule=('inside: 0.023 <= V_M1 <= 0.045 for all three r_T; partly inside: for '
                      'some; else outside by the factor from the nearest bracket end and r_T'),
                pressures_equal_to_models=pressures, P0_psia=RC_P0_PSIA,
                B7_P_equivalent_psia={m: b7['models'][m]['P_equivalent_psia'] for m in MODELS},
                note='V_M is proportional to the assumed pressure at the voids (G5)')


def reading_r3(rc: _RC, dig) -> dict:
    import math as _m
    panel = _panel(dig, 'tm2318_fig03a')
    curve = _curve(panel, 'calculated')
    sym = _set(panel, 'experimental')
    out = {}
    for rT in RC_RTS:
        K = rc.k('ker', 5.0, rT)
        if K is None:
            out[_rt_id(rT)] = dict(status=UNAVAILABLE, word=UNAVAILABLE)
            continue
        rows = {}
        for tag, pts, u, xkey in (
                ('curve_nodes', [n for n in curve['reading']['nodes'] if not n.get('missing')],
                 curve['reading']['uncertainty']['y'], 'node'),
                ('symbols', sym['points'], sym['reading']['uncertainty']['y'], 'x_value')):
            items_ = []
            for p in pts:
                f = (float(Fraction(repr(float(p['node'])))) if xkey == 'node'
                     else float(p['x_value']))
                k = rc.at(K, f)
                if k is None:
                    items_.append(dict(f_cps=f, status=UNAVAILABLE, ambiguous=p['ambiguous']))
                    continue
                ratio = float(abs(k)) / p['y_value']
                d = abs(_m.log10(ratio))
                items_.append(dict(f_cps=f, K_rho_modulus=float(abs(k)), digitized=p['y_value'],
                                   ratio=ratio, d_decades=d, two_u=2.0 * u,
                                   word=WORD_CONSISTENT if d <= 2.0 * u else WORD_NOT_CONSISTENT,
                                   ambiguous=p['ambiguous']))
            judged = [i for i in items_ if 'word' in i]
            rows[tag] = dict(items=items_, u_decades=u,
                             n_consistent_all=sum(i['word'] == WORD_CONSISTENT for i in judged),
                             n_all=len(judged),
                             n_consistent_unflagged=sum(i['word'] == WORD_CONSISTENT
                                                        for i in judged if not i['ambiguous']),
                             n_unflagged=sum(not i['ambiguous'] for i in judged))
        out[_rt_id(rT)] = rows
    return dict(rule='consistent when |log10(|K_rho|/digitized)| <= 2 u_y; 5 MW', by_r_T=out)


def reading_r4(rc: _RC, gp_ref: dict, r1: dict, cfg) -> dict:
    t4 = _table(cfg, 'tm2318_table4')
    f1 = {n: float(F0 * n) for n in RC_F1_HARMONICS}
    ftxt = {_harmonic(f): f for f in t4}
    tab = {m: {n: _fnum(t4[ftxt[n]][f'model_{m}']) / _fnum(t4[ftxt[1]][f'model_{m}'])
               for n in RC_F1_HARMONICS[1:] if n in ftxt} for m in MODELS}
    exp = {}
    for scheme in SCHEMES[1:]:
        t = {_harmonic(f): _fnum(r['G']) for f, r in _table(cfg, SCHEME_TABLE[scheme]).items()}
        exp[scheme] = {n: t[n] / t[1] for n in RC_F1_HARMONICS[1:] if n in t and 1 in t}
    out = {}
    for rT in RC_RTS:
        gp = gp_ref.get(('ker', 5.0, rT))
        if gp is None:
            out[_rt_id(rT)] = dict(status=UNAVAILABLE, word=UNAVAILABLE)
            continue
        g1 = rc.at(gp, f1[1])
        model = {}
        for n in RC_F1_HARMONICS[1:]:
            gn = rc.at(gp, f1[n])
            model[n] = None if (g1 is None or gn is None) else float(abs(gn) / abs(g1))
        ents = [e for e in r1['by_r_T'][_rt_id(rT)] if e['V_M'] is not None]

        def wmean(es):
            if not es:
                return None
            w = [1.0 / e['harmonic'] ** 2 for e in es]
            return sum(wi * e['V_M'] for wi, e in zip(w, es)) / sum(w)
        per = {s: wmean([e for e in ents if e['scheme'] == s]) for s in SCHEMES}
        vals = [v for v in per.values() if v is not None]
        out[_rt_id(rT)] = dict(model_ratio={str(n): v for n, v in model.items()},
                               weighted_mean_pooled=wmean(ents), weighted_mean_per_scheme=per,
                               mean_of_schemes=(sum(vals) / len(vals)) if vals else None)
    return dict(rule='|G_P(omega_n)|/|G_P(omega_1)|, n = 2..6; weights 1/n^2 (n = f/0.025)',
                table4_ratio={m: {str(n): v for n, v in d.items()} for m, d in tab.items()},
                tables_1_3_ratio={s: {str(n): v for n, v in d.items()} for s, d in exp.items()},
                by_r_T=out)


def _weights(layout: str) -> dict:
    """Overlap of bins 4..17 with [0.5, 2.0] cps: 'k d' (owner ruling) or the
    pre-ruling '(k + 1/2) d' layout (bin k spans [k d, (k + 1) d])."""
    out = {}
    for k in range(RC_F2_BINS[0], RC_F2_BINS[1] + 1):
        if layout == 'k d':
            lo, hi = BIN_EDGES(k)
        else:
            lo, hi = RC_BIN_D * k, RC_BIN_D * (k + 1)
        out[k] = (min(hi, B5_BAND[1]) - max(lo, B5_BAND[0])) / (hi - lo)
    return out


def kbar2(rc: _RC, K, layout: str = 'k d') -> dict:
    ws = _weights(layout)
    if K is None:
        return dict(value=None, unavailable_bins=sorted(ws), unit_missing=True,
                    weights={str(k): f'{w.numerator}/{w.denominator}' for k, w in ws.items()},
                    layout=layout)
    num = den = 0.0
    missing = []
    for k, w in ws.items():
        f = float(RC_BIN_D * k) if layout == 'k d' else float(RC_BIN_D * (2 * k + 1) / 2)
        v = rc.at(K, f)
        if v is None:
            missing.append(k)
            continue
        num += float(w) * float(abs(v)) ** 2
        den += float(w)
    return dict(value=None if missing else num / den, unavailable_bins=missing,
                weights={str(k): f'{w.numerator}/{w.denominator}' for k, w in ws.items()},
                layout=layout)


def _r5_one(kb, items) -> dict:
    res = dict(Kbar2=kb['value'], layout=kb['layout'], unavailable_bins=kb['unavailable_bins'])
    alphas = {}
    for iid in ('tm2315_p27_fit_v0_0', 'tm2315_p27_fit_v0_0p1'):
        alpha = _fnum(_val(items, iid))
        if kb['value'] is None:
            alphas[_val(items, iid)] = dict(S_P=None, one_sided=_pressure_word(None),
                                            two_sided=_pressure_word(None))
            continue
        s_p = alpha * (100.0 * RC_P0_PSIA / RC_A_V) ** 2 / kb['value']
        one = math.sqrt(RC_BAND_WIDTH_CPS * s_p)
        two = math.sqrt(2.0 * RC_BAND_WIDTH_CPS * s_p)
        alphas[_val(items, iid)] = dict(
            alpha_per_vol_pct2=alpha, S_P_psi2_per_cps=s_p,
            one_sided=dict(rms_psi=one, **_pressure_word(one)),
            two_sided=dict(rms_psi=two, **_pressure_word(two)))
    res['alpha'] = alphas
    return res


def reading_r5(rc: _RC, items, powers) -> dict:
    out = {}
    for P in powers:
        for rT in (RC_RTS if P else (None,)):
            K = rc.k('ker', P, rT)
            key = f'P{_rt_id(P)}' + ('' if rT is None else f'__rT{_rt_id(rT)}')
            if K is None:
                out[key] = dict(status=UNAVAILABLE, word=UNAVAILABLE)
                continue
            out[key] = dict(primary=_r5_one(kbar2(rc, K, 'k d'), items),
                            secondary_pre_ruling=_r5_one(kbar2(rc, K, '(k + 1/2) d'), items))
    return dict(rule=('Kbar2 = sum w_k |K_rho(f_k)|^2/sum w_k over bins 4..17; S_P = alpha (100 '
                      'P0/a_V)^2/Kbar2 (psi^2/cps, independent of V); rms over 0.5-2 cps '
                      'sqrt(1.5 S_P) one-sided, sqrt(3 S_P) two-sided'),
                primary_layout='bin centers k d (owner ruling 2026-11-13), B5 weights',
                secondary_layout='(k + 1/2) d, weights of the pre-ruling layout (labeled)',
                by_case=out)


def _bins(h) -> dict:
    return {b['k']: b for b in h['bins']}


def _bin_of(f: float) -> int:
    """The bin k with (k - 1/2) d <= f < (k + 1/2) d."""
    k = int(math.floor(Fraction(repr(f)) / RC_BIN_D + Fraction(1, 2)))
    return k


def reading_r6(rc: _RC, dig, items, powers) -> dict:
    p4 = _panel(dig, 'tm2315_fig04')
    p8 = _panel(dig, 'tm2315_fig08')
    k_norm = _bin_of(RC_NORM_CPS)
    k_02 = _bin_of(RC_FALL[0])
    fig4 = {}
    for sid in ('vf030', 'vf0095'):
        ps = _set(p4, sid)
        pts = [p for p in ps['points'] if 0.2 <= p['x_value'] <= 4.0]
        norm = _nearest(ps['points'], RC_NORM_CPS)
        interp = {}
        for tag, only in (('all', False), ('unflagged', True)):
            use = _pts(ps, only)
            nn = _nearest(use, RC_NORM_CPS) if use else None
            vals = {}
            for t in RC_F3:
                y = _interp_log(use, float(Fraction(t))) if use else None
                vals[t] = None if (y is None or nn is None) else 10.0 ** (y - nn['y'])
            interp[tag] = vals
        fig4[sid] = dict(norm_symbol=dict(f=norm['x_value'], ambiguous=norm['ambiguous']),
                         symbols=[dict(f=p['x_value'], normalized=10.0 ** (p['y'] - norm['y']),
                                       ambiguous=p['ambiguous']) for p in pts],
                         interpolated_at_F3=interp)
    b6 = reading_b6(dig)
    out = {}
    for P in powers:
        for rT in (RC_RTS if P else (None,)):
            K = rc.k('ker', P, rT)
            key = f'P{_rt_id(P)}' + ('' if rT is None else f'__rT{_rt_id(rT)}')
            if K is None:
                out[key] = dict(status=UNAVAILABLE, word=UNAVAILABLE)
                continue
            k1 = rc.at(K, RC_NORM_CPS)
            shape = {}
            for t in RC_F3:
                v = rc.at(K, float(Fraction(t)))
                shape[t] = (None if (v is None or k1 is None)
                            else float(abs(v)) ** 2 / float(abs(k1)) ** 2)
            ka, kb_ = rc.at(K, RC_FALL[0]), rc.at(K, RC_FALL[1])
            fall_model = (None if (ka is None or kb_ is None)
                          else math.log10(float(abs(ka)) ** 2 / float(abs(kb_)) ** 2))
            spectra = {}
            for h in p8.get('histograms') or []:
                bins = _bins(h)
                bn = bins.get(k_norm)
                kn = rc.at(K, float(RC_BIN_D * k_norm))
                rows = []
                for k in range(RC_R6_BINS[0], RC_R6_BINS[1] + 1):
                    b = bins.get(k)
                    kv = rc.at(K, float(RC_BIN_D * k))
                    if (b is None or 'y_value' not in b or bn is None or 'y_value' not in bn
                            or kv is None or kn is None):
                        rows.append(dict(k=k, f_cps=float(RC_BIN_D * k), status=UNAVAILABLE))
                        continue
                    sp = (b['y_value'] / float(abs(kv)) ** 2) / (bn['y_value'] / float(abs(kn)) ** 2)
                    rows.append(dict(k=k, f_cps=float(RC_BIN_D * k), S_P_ratio=sp,
                                     flagged=bool(b['ambiguous'] or bn['ambiguous'])))
                b2 = bins.get(k_02)
                fall = (math.log10(b2['y_value'] / bn['y_value'])
                        if (b2 is not None and bn is not None and 'y_value' in b2
                            and 'y_value' in bn) else None)
                spectra[h['id']] = dict(implied_S_P_over_bin_norm=rows, fall_decades=fall,
                                        fall_flagged=bool((b2 or {}).get('ambiguous')
                                                          or (bn or {}).get('ambiguous')))
            out[key] = dict(model_shape_at_F3=shape, model_fall_decades=fall_model,
                            fig8=spectra)
    return dict(rule=('|K_rho(f)|^2/|K_rho(1 cps)|^2 at F3 (white pressure: NPSD proportional '
                      'to |K_rho|^2); implied S_P(bin k)/S_P(bin %d) = (NPSD_k/|K_rho(k d)|^2)/'
                      '(NPSD_%d/|K_rho(%d d)|^2); falls 0.2 -> 1 cps in decades (bins %d and %d)'
                      % (k_norm, k_norm, k_norm, k_02, k_norm)),
                norm_bin=k_norm, fall_bins=[k_02, k_norm], fig4=fig4,
                fig4_falls_B6=b6['readings'],
                printed_falls=dict(measured=items['tm2315_p15_fall_measured']['printed'],
                                   calculated_white=items['tm2315_p15_fall_calculated']['printed'],
                                   qualifier='about', locator='[2315] p. 15'),
                by_case=out)


def reading_r7(rc: _RC, gp: dict, r1_primary: dict, cfg, items, vf_ref) -> dict:
    P, rT = RC_SENS
    base_vm1 = _vm1(r1_primary['by_r_T'][_rt_id(rT)])
    base_kb = kbar2(rc, rc.k('ker', P, rT))['value']
    out = {}
    for series, what in (('s4', 'fission input for the absorption input (rho = 1, P5c S4)'),
                         ('s3', 'E3 coefficients (P5c s3_channels)')):
        g = gp.get((series, P, rT))
        ents = []
        for scheme, ftxt, n, gtxt in _printed_g(cfg, items):
            if n != 1:
                continue
            v = None if g is None else rc.at(g, float(Fraction(ftxt)))
            ents.append(dict(harmonic=1, V_M=None if v is None
                             else _fnum(gtxt) / float(abs(v)) * vf_ref))
        vm1 = _vm1(ents)
        kb = kbar2(rc, rc.k(series, P, rT))['value']
        out[series] = dict(what=what, V_M1=vm1, Kbar2=kb,
                           V_M1_rel_change=(None if (vm1 is None or base_vm1 is None)
                                            else vm1 / base_vm1 - 1.0),
                           Kbar2_rel_change=(None if (kb is None or base_kb is None)
                                             else kb / base_kb - 1.0))
    return dict(at=dict(power_MW=P, r_T=rT), primary=dict(V_M1=base_vm1, Kbar2=base_kb),
                sensitivities=out)


def _collect_words(obj, path='') -> dict:
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f'{path}/{k}'
            if k in ('word', 'words') and isinstance(v, str):
                out[p] = v
            else:
                out.update(_collect_words(v, p))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(_collect_words(v, f'{path}[{i}]'))
    return out


def rc_evaluate(runs: dict, model: dict, loaded: dict, dig: dict, driver: dict | None) -> dict:
    """Judge V-C1..V-C9 and compute R1-R7 on one run."""
    import numpy as np
    MC = _p5c()
    cfg, items = loaded['cfg'], loaded['items']
    grid = rc_grid(dig)
    f = np.asarray(grid['f_hz'], dtype=float)
    omega = 2.0 * math.pi * f
    M = max(int(r['meta']['unit']['n']) for r in runs.values())
    smoke = M != RC_MESH or any(bool(r['meta'].get('smoke')) for r in runs.values())
    checks = {}
    # V-C9 completeness (first: the rest reads the units)
    planned = [u['id'] for u in rc_plan(M)]
    missing = [rid for rid in planned if rid not in runs]
    extra = sorted(set(runs) - set(planned))
    errors = sorted(rid for rid, r in runs.items()
                    if r['meta'].get('status') != 'ok' or r['arrays'] is None)
    v9 = []
    commits = sorted({r['meta'].get('commit') for r in runs.values()})
    if len(commits) != 1 or not commits[0]:
        v9.append(dict(item='one commit', got=commits))
    for rid, r in runs.items():
        m = r['meta']
        miss = [k for k in ('pins', 'commit', 'tree', 'script') if not m.get(k)]
        if r['arrays'] is not None:
            a = r['arrays']
            if m['unit']['kind'] != 'sys':
                if 'f_hz' not in a or a['f_hz'].shape != f.shape or not np.array_equal(a['f_hz'], f):
                    miss.append('grid')
            if m['unit']['kind'] == 'ker':
                miss += [k for k in ('thermal_above_omega_res', 'advected_above_omega_res',
                                     'below_verified_band', 'above_verified_band', 'omega_T',
                                     'K_rho', 'backward_error', 'thermal_backward_error')
                         if k not in a]
        if miss:
            v9.append(dict(unit=rid, missing=miss))
    if driver is None:
        v9.append(dict(item='driver record', missing=True))
    else:
        dmiss = [k for k in ('host_label', 'environment', 'blas_kernel', 'commit')
                 if not driver.get(k)]
        if dmiss:
            v9.append(dict(item='driver record', missing=dmiss))
        if driver.get('commit') and commits and driver['commit'] != commits[0]:
            v9.append(dict(item='driver commit', got=driver['commit']))
    checks['V-C9'] = dict(passed=not (missing or extra or errors or v9), missing_units=missing,
                          unplanned_units=extra, error_units=errors, failures=v9,
                          n_planned=len(planned))
    # V-C1 pins
    src = rc_sources(model)
    v1 = list(src['mismatched'])
    want = _rc_pins(model, src)
    for rid, r in runs.items():
        if r['meta'].get('pins') != want:
            v1.append(f'unit {rid}: pins differ from the tree files')
    lc = MC.load_config(model['cfg']['model']['config'])
    h5_here = MC._h5_status(lc['cfg'])
    h5_run = (driver or {}).get('endf_h5') or {}
    for where, h in (('summary host', h5_here), ('run host', h5_run)):
        if h.get('status') not in MC.H5_ACCEPTED_STATUSES:
            v1.append(f'ENDF h5 on the {where}: {h.get("status")}')
    checks['V-C1'] = dict(passed=not v1, failures=v1, sha256=src['sha256'],
                          endf_h5=dict(summary_host=h5_here, run_host=h5_run))
    ok = {rid: r for rid, r in runs.items() if r['arrays'] is not None}
    # V-C2, V-C3
    sysr = {rid: r['arrays'] for rid, r in ok.items() if r['meta']['unit']['kind'] == 'sys'}
    checks['V-C2'] = dict(passed=all(bool(a['VC2_pass']) for a in sysr.values())
                          and all(f'sys__N{n}' in sysr for n in (M, M // 2)),
                          units=sorted(sysr),
                          sigma_a_equal={k: bool(a['sigma_a_equal']) for k, a in sysr.items()})
    checks['V-C3'] = dict(passed=all(float(a['rho_A_rel_diff']) <= VC3_TOL for a in sysr.values())
                          and len(sysr) == 2, tol=VC3_TOL,
                          values={k: dict(rho_A=float(a['rho_A']), rho_A_half=float(a['rho_A_half']),
                                          rel_diff=float(a['rho_A_rel_diff']))
                                  for k, a in sysr.items()})
    # V-C4
    kers = {rid: r for rid, r in ok.items() if r['meta']['unit']['kind'] == 'ker'}
    v4 = {}
    for rid, r in kers.items():
        a = r['arrays']
        v4[rid] = dict(backward_error_max=float(np.max(a['backward_error'])),
                       thermal_backward_error_max=float(np.max(a['thermal_backward_error'])))
    checks['V-C4'] = dict(passed=bool(v4) and all(v['backward_error_max'] <= VC4_TOL and
                                                  v['thermal_backward_error_max'] <= VC4_TOL
                                                  for v in v4.values()),
                          tol=VC4_TOL, values=v4)
    # V-C6 (gives the unavailable mask)
    v6 = ok.get(f'v6__N{M}')
    if v6 is None:
        # V-C6 cannot be judged: no frequency is known to be available, so every
        # reading is unavailable (as for a missing kernel unit)
        unav = np.ones(f.size, dtype=bool)
        checks['V-C6'] = dict(passed=False, reason='v6 unit missing or without arrays: every '
                                                   'frequency unavailable')
    else:
        a = v6['arrays']
        rel = np.asarray(a['rel_err'])
        refused = np.asarray(a['refused'], dtype=bool)
        judged = np.asarray(a['judged'], dtype=bool)
        bad = ~refused & ~(rel <= VC6_TOL)
        failed = judged & bad
        excluded = (~judged) & bad
        unav = refused | excluded
        checks['V-C6'] = dict(
            passed=bool(not failed.any()), tol=VC6_TOL, judged_from_rad_s=VC6_FROM,
            n_frequencies=int(f.size), n_judged=int(judged.sum()),
            worst_judged=(float(np.nanmax(np.where(judged & ~refused, rel, np.nan)))
                          if (judged & ~refused).any() else None),
            failed_f_cps=[float(x) for x in f[failed]],
            refused_f_cps=[float(x) for x in f[refused]],
            excluded_f_cps=[float(x) for x in f[excluded]],
            rel_err_excluded=[float(x) for x in rel[excluded]],
            unavailable_f_cps=[float(x) for x in f[unav]],
            refusal_messages=next((r.get('refusals') for r in (driver or {}).get('runs') or []
                                   if r.get('unit') == f'v6__N{M}'), None))
    rc = _RC(runs, grid, M, unav)
    # V-C5 mesh
    v5rows, v5fail = [], []
    for rid, r in kers.items():
        u = r['meta']['unit']
        if int(u['n']) != M or not rid.startswith('ker__'):
            continue
        half = rid.replace(f'__N{M}', f'__N{M // 2}')
        if half not in kers:
            v5fail.append(dict(pair=rid, reason='the M/2 unit is missing'))
            continue
        a = np.abs(np.asarray(r['arrays']['K_rho']))
        b = np.abs(np.asarray(kers[half]['arrays']['K_rho']))
        d = np.abs(a - b) / a
        worst = int(np.argmax(d))
        row = dict(pair=[rid, half], max_rel=float(d.max()), at_f_cps=float(f[worst]),
                   n_over=int((d > VC5_TOL).sum()))
        v5rows.append(row)
        if not (d <= VC5_TOL).all():
            v5fail.append(row)
    checks['V-C5'] = dict(passed=not v5fail and len(v5rows) == 1 + len(RC_RTS), tol=VC5_TOL,
                          definition='| |K_rho,M| - |K_rho,M/2| | / |K_rho,M| at every grid '
                                     'frequency', pairs=v5rows, failures=v5fail)
    # V-C7 the feedback share in the noise band
    xs = []
    K0 = rc.K.get(('ker', 0.0, None))
    for rT in RC_RTS:
        K5 = rc.K.get(('ker', 5.0, rT))
        if K0 is None or K5 is None:
            continue
        for fv in grid['sets']['F2']:
            a5, a0 = rc.at(K5, fv), rc.at(K0, fv)
            if a5 is None or a0 is None:
                continue
            xs.append((abs(float(abs(a5)) / float(abs(a0)) - 1.0), fv, rT))
    x = max(xs) if xs else None
    use_5 = x is not None and x[0] <= VC7_X
    checks['V-C7'] = dict(passed=x is not None, x=None if x is None else x[0],
                          at_f_cps=None if x is None else x[1], at_r_T=None if x is None else x[2],
                          threshold=VC7_X,
                          band_readings=('5 MW (the feedback share in the noise band is at most '
                                         '5e-2)' if use_5 else
                                         f'0 and 5 MW, {WORD_FEEDBACK}'))
    band_powers = (5.0,) if use_5 else (0.0, 5.0)
    # V-C8 wiring, and G_P at VF_ref for the readings
    dm = MC.derived_model(lc['cfg'])
    vf_ref = _fnum(_val(items, model['cfg']['void']['vf_ref_item']))
    v8, gp_ref = [], {}
    for key, K in rc.K.items():
        for V in RC_WIRING_V:
            g = rc_gp(K, omega, V, u_cm_s=dm['u_cm_s'], L_cm=dm['length_cm'])
            den = float(np.abs(g['closed']).max())
            v8.append(dict(unit=key[0], power_MW=key[1], r_T=key[2], V=V,
                           rel=float(np.abs(g['K_aug'] - g['closed']).max()) / den))
        gp_ref[key] = rc_gp(K, omega, vf_ref / 100.0, u_cm_s=dm['u_cm_s'],
                            L_cm=dm['length_cm'])['K_aug']
    checks['V-C8'] = dict(passed=bool(v8) and all(v['rel'] <= VC8_TOL for v in v8), tol=VC8_TOL,
                          worst=max((v['rel'] for v in v8), default=None), n=len(v8),
                          definition='max|K_aug[:, 1, 0] - (a_V V/P0) K_rho|/max|(a_V V/P0) '
                                     'K_rho|, continuum_csd with h_inf = -a_V K_rho',
                          values=v8)
    passed = all(c['passed'] for c in checks.values())
    # readings
    b7 = reading_b7(dig, cfg, items)
    r1 = reading_r1(rc, gp_ref, cfg, items, vf_ref)
    readings = dict(
        R1=r1, R2=reading_r2(r1, b7), R3=reading_r3(rc, dig), R4=reading_r4(rc, gp_ref, r1, cfg),
        R5=dict(powers_MW=list(band_powers),
                marked=None if use_5 else WORD_FEEDBACK, **reading_r5(rc, items, band_powers)),
        R6=dict(powers_MW=list(band_powers),
                marked=None if use_5 else WORD_FEEDBACK,
                **reading_r6(rc, dig, items, band_powers)),
        R7=reading_r7(rc, gp_ref, r1, cfg, items, vf_ref))
    flags = {}
    for (s, P, rT), _K in rc.K.items():
        r = next(r for r in runs.values() if r['meta']['unit']['id'].startswith(s + '__')
                 and r['meta']['unit']['kind'] == 'ker' and int(r['meta']['unit']['n']) == M
                 and float(r['meta']['unit']['power_MW']) == P
                 and (r['meta']['unit']['r_T'] is None if rT is None
                      else r['meta']['unit']['r_T'] == rT))
        a = r['arrays']
        flags[r['meta']['unit']['id']] = dict(
            omega_T_rad_s=float(a['omega_T']),
            thermal_above_f_cps=[float(x) for x in f[np.asarray(a['thermal_above_omega_res'], bool)]],
            advected_above_n=int(np.asarray(a['advected_above_omega_res'], bool).sum()),
            below_band_f_cps=[float(x) for x in f[np.asarray(a['below_verified_band'], bool)]],
            above_band_f_cps=[float(x) for x in f[np.asarray(a['above_verified_band'], bool)]])
    return dict(checks=checks, passed=passed, readings=readings, flags=flags, smoke=smoke,
                mesh_M=M, grid=dict(sets=grid['sets'], n=len(grid['f_hz'])),
                unavailable_f_cps=[float(x) for x in f[unav]],
                words=_collect_words(readings), K_by_unit={rid: r['arrays']['K_rho']
                                                          for rid, r in kers.items()})


def rc_overlap(main: dict, other: dict) -> dict:
    import numpy as np
    rows, fails = [], []
    for rid, a in main['K_by_unit'].items():
        b = other['K_by_unit'].get(rid)
        if b is None:
            fails.append(dict(unit=rid, reason='missing in the overlap run'))
            continue
        a = np.asarray(a)
        b = np.asarray(b)
        if a.shape != b.shape:
            fails.append(dict(unit=rid, reason='shape differs'))
            continue
        per = np.abs(b - a) / np.abs(a)
        mx = float(np.abs(b - a).max()) / float(np.abs(a).max())
        row = dict(unit=rid, max_rel_per_element=float(per.max()), max_rel_max_denominator=mx)
        rows.append(row)
        if not (per.max() <= OVERLAP_RTOL and mx <= OVERLAP_RTOL):
            fails.append(row)
    wa, wb = main['words'], other['words']
    diff = sorted(k for k in set(wa) | set(wb) if wa.get(k) != wb.get(k))
    if diff:
        fails.append(dict(words_differ=diff[:50], n=len(diff)))
    return dict(passed=not fails, tol=OVERLAP_RTOL, K_rho=rows, n_words=len(wa),
                words_identical=not diff, failures=fails,
                rule='every K_rho within 1e-9 relative (per element and against max|.|) and '
                     'every word of R1-R7 identical (card H)')


def summary_command(args) -> int:
    out = _fresh_output(args.output_dir)
    model = load_model(args.config)
    src = rc_sources(model)
    loaded = load_printed(model['cfg']['printed']['path'])
    dig = load_digitized(model['cfg']['digitized']['directory'])
    _pin_check(dig, loaded['cfg'])
    runs = _rc_load_runs(args.runs)
    driver = _rc_driver_record(args.driver_record, args.runs)
    res = rc_evaluate(runs, model, loaded, dig, driver)
    overlap = None
    if args.overlap_runs:
        oruns = _rc_load_runs(args.overlap_runs)
        odriver = _rc_driver_record(args.overlap_driver_record, args.overlap_runs)
        ores = rc_evaluate(oruns, model, loaded, dig, odriver)
        overlap = rc_overlap(res, ores)
        overlap.update(overlap_checks_passed=ores['passed'],
                       overlap_driver=_driver_kernel_view(odriver or {},
                                                          ('host_label', 'blas_kernel')))
        if not ores['passed']:           # a check failing on the rerun fails the overlap (exit 1)
            overlap['failures'].append(dict(overlap_checks_failed=sorted(
                k for k, v in ores['checks'].items() if not v['passed'])))
            overlap['passed'] = False
    passed = res['passed'] and (overlap is None or overlap['passed'])
    ident = tree_identity()
    script = Path(__file__).resolve()
    out.mkdir(parents=True, exist_ok=False)
    drv_summary = None
    if driver is not None:
        drv_summary = _driver_kernel_view(driver, ('host_label', 'blas_kernel', 'environment',
                                                   'procs', 'commit', 'tree', 'tree_dirty',
                                                   'chunk', 'gateway', 'source',
                                                   'source_sha256', 'started_utc',
                                                   'finished_utc', 'wall_s', 'exit_code',
                                                   'endf_h5', 'smoke'))
    summary = dict(record='rc-summary', schema=RC_SCHEMA, task=RC_TASK,
                   checks=res['checks'], passed=passed, overlap=overlap,
                   of_record=not res['smoke'], mesh_M=res['mesh_M'], grid=res['grid'],
                   unavailable_f_cps=res['unavailable_f_cps'], flags=res['flags'],
                   driver=drv_summary,
                   runs=dict(directory=_scrub(str(Path(args.runs).resolve())),
                             unit_manifests={rid: r['manifest_sha256']
                                             for rid, r in sorted(runs.items())}),
                   stand_ins=dict(void_model='M-C1 (uniform quasi-static compression), G2',
                                  void_coefficient_per_unit_void_fraction=RC_A_V,
                                  pressure_psia=RC_P0_PSIA, detector='core-average power (P5c)',
                                  notes=dict(G4=model['cfg']['void']['void_coefficient_note'],
                                             G5=model['cfg']['void']['pressure_note'])))
    raw_s = (json.dumps(summary, indent=1, sort_keys=True, default=float) + '\n').encode()
    (out / 'summary.json').write_bytes(raw_s)
    body = dict(record='rc-readings', schema=RC_SCHEMA, task=RC_TASK, readings=res['readings'],
                words=res['words'])
    raw_r = (json.dumps(body, indent=1, sort_keys=True, default=float) + '\n').encode()
    (out / 'readings.json').write_bytes(raw_r)
    manifest = dict(
        schema=RC_SCHEMA, task=RC_TASK, subcommand='summary', created_utc=_now(),
        config=dict(path=model['path'], sha256=model['sha256'], format=MODEL_FORMAT),
        pins=_rc_pins(model, src), commit=ident['commit'], tree=ident['tree'],
        dirty=ident['dirty'], dirty_paths=ident['dirty_paths'],
        script=dict(path=_scrub(str(script)), sha256=_sha256_file(script)),
        runs=_scrub(str(Path(args.runs).resolve())),
        overlap_runs=(_scrub(str(Path(args.overlap_runs).resolve())) if args.overlap_runs
                      else None),
        msrnoise_model_values_seen=True, of_record=not res['smoke'], passed=passed,
        checks={k: v['passed'] for k, v in res['checks'].items()},
        overlap_passed=None if overlap is None else overlap['passed'],
        python=platform.python_version(),
        artifacts={'summary.json': _sha256_bytes(raw_s), 'readings.json': _sha256_bytes(raw_r)})
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, sort_keys=True) + '\n',
                                       encoding='utf-8')
    for k, v in res['checks'].items():
        print(f'{k}: {"pass" if v["passed"] else "FAIL"}')
    if overlap is not None:
        print(f'overlap: {"pass" if overlap["passed"] else "FAIL"}')
    print(f'record: {_scrub(str(out))}')
    return 0 if passed else 1


# ===========================================================================
# phase RD (level d): the closed loop
# ===========================================================================
RD_SCHEMA = 'msrnoise.void.msre_replication.rd'
RD_TASK = 'TASK-20261025-07 RD'
CLOSED_LOOP_FORMAT = 'msrnoise-msre-void-closed-loop/1'
DEFAULT_CLOSED_LOOP = 'configs/void/msre_void_closed_loop.yaml'
RD_MESH = 4096                       # G_P of RC: 4096 cells, 5 MW, r_T 0.5, absorption input
RD_POWER_MW = 5.0
RD_R_T = 0.5
RD_ALPHA0 = 4.5e-4                   # truth: mean void fraction (0.045 vol %)
RD_FS = 6.4                          # Hz
RD_N = 2 ** 15                       # samples (5120 s = 128 periods of 40 s)
RD_A_PSI = 0.3                       # sawtooth peak to peak (psi)
RD_N_HARMONICS = 127                 # band-limited ideal sawtooth, n = 1..127
RD_BAND_HZ = (5.0e-3, 3.0)           # background band
RD_S_N = 1.0e-6                      # pressure-sensor noise, psi^2/Hz, one-sided, flat
RD_SNR_BW = 0.0125                   # cps: the analog bandwidth ([2318] p. 27)
RD_R = 64                            # replicates per study
RD_STUDIES = ((10.0, 2026111201), (1.0, 2026111203))   # (SNR, SeedSequence entropy)
RD_HARMONICS = (1, 2, 3, 4, 5, 6)
RD_NPERSEG = 2048                    # Welch: 8 periods
RD_FACTOR = 'cholesky'
D1_POWER_RTOL = 1.0e-12
D1_EST_RTOL = 1.0e-10
D1_VOID_RTOL = 1.0e-10
D2_SNR = 10.0
D2_HARMONIC = 1
D2_SIDAK = 2.648467                  # m = 5, df 63, two-sided 0.05 (card D.7)
# RD2 (card addendum 2026-11-26): the replicate count R and the first replicate R0 as options.
# Sidak m = 5, two-sided family 0.05, df R - 1 (scipy 1.18.1; RD2 A.6).
RD_D2_SIDAK = {64: 2.648467, 1024: 2.573542}
# admitted (R, R0): OQ-G1 (a), nested from r = 0; (1024, 64) only under OQ-G1 (b), not ruled
RD_ADMITTED = ((64, 0), (1024, 0))
RD_SUBSET_R = 64                     # the R = 64 record's replicates, r < 64 (subset_r64)
RD_SCATTER_NMAX = (3, 4, 5)          # readings_scatter: harmonics n = 1..k
RD_IDENTITY_RTOL = 1.0e-9            # K_rho at n = 1..6 against RC's record (RC's overlap rule)
RD_OVERLAP_RTOL = 1.0e-9
RD_OVERLAP_T_ATOL = 1.0e-6
RD_RC_UNIT = '00runs/void/2026-11-13/rc-model-M4096/ker__P5__rT0p5__N4096'
RD_ESTIMATORS = ('E1', 'E2', 'E3')
RD_D2_STATS = ('Re_E2', 'Im_E2', 'Re_E3', 'Im_E3', 'E1_line')

_CL_KEYS = {
    None: {'format', 'name', 'description', 'model', 'rc_record', 'printed', 'void', 'records',
           'background', 'replicates', 'estimators', 'criteria', 'overlap', 'note'},
    'model': {'config', 'config_sha256', 'script', 'script_sha256', 'mesh_cells', 'power_MW',
              'r_T', 'input'},
    'rc_record': {'unit_directory', 'result_sha256', 'manifest_sha256'},
    'printed': {'path', 'sha256'},
    'void': {'model', 'void_coefficient_per_unit_void_fraction', 'pressure_psia',
             'truth_void_fraction', 'vf_ref_item'},
    'records': {'fs_hz', 'n_samples', 'sawtooth_amplitude_psi', 'f0_cps', 'n_harmonics'},
    'background': {'factor', 'band_hz', 'pressure_psd_psi2_per_hz', 'snr_bandwidth_cps',
                   'snr_note'},
    'replicates': {'count', 'studies'},
    'estimators': {'harmonics', 'fft_bin_per_harmonic', 'welch_nperseg',
                   'welch_bin_per_harmonic'},
    'criteria': {'d1_power_rtol', 'd1_estimate_rtol', 'd1_void_rtol', 'd2_snr', 'd2_harmonic',
                 'd2_sidak_bound', 'rc_identity_rtol'},
    'overlap': {'estimate_rtol', 't_atol'},
}
_CL_FIXED = {
    ('model', 'config'): 'configs/feedback/msre_235u.yaml',
    ('model', 'script'): 'scripts/msre_feedback_compare.py',
    ('model', 'mesh_cells'): RD_MESH,
    ('model', 'power_MW'): RD_POWER_MW,
    ('model', 'r_T'): RD_R_T,
    ('model', 'input'): 'absorption',
    ('rc_record', 'unit_directory'): RD_RC_UNIT,
    ('printed', 'path'): DEFAULT_PRINTED,
    ('void', 'model'): 'M-C1',
    ('void', 'void_coefficient_per_unit_void_fraction'): RC_A_V,
    ('void', 'pressure_psia'): RC_P0_PSIA,
    ('void', 'truth_void_fraction'): RD_ALPHA0,
    ('void', 'vf_ref_item'): 'tm2318_p40_vf_ref',
    ('records', 'fs_hz'): RD_FS,
    ('records', 'n_samples'): RD_N,
    ('records', 'sawtooth_amplitude_psi'): RD_A_PSI,
    ('records', 'f0_cps'): '0.025',
    ('records', 'n_harmonics'): RD_N_HARMONICS,
    ('background', 'factor'): RD_FACTOR,
    ('background', 'band_hz'): list(RD_BAND_HZ),
    ('background', 'pressure_psd_psi2_per_hz'): RD_S_N,
    ('background', 'snr_bandwidth_cps'): RD_SNR_BW,
    ('replicates', 'count'): RD_R,
    ('replicates', 'studies'): [dict(snr=s, seed=e) for s, e in RD_STUDIES],
    ('estimators', 'harmonics'): list(RD_HARMONICS),
    ('estimators', 'fft_bin_per_harmonic'): 128,
    ('estimators', 'welch_nperseg'): RD_NPERSEG,
    ('estimators', 'welch_bin_per_harmonic'): 8,
    ('criteria', 'd1_power_rtol'): D1_POWER_RTOL,
    ('criteria', 'd1_estimate_rtol'): D1_EST_RTOL,
    ('criteria', 'd1_void_rtol'): D1_VOID_RTOL,
    ('criteria', 'd2_snr'): D2_SNR,
    ('criteria', 'd2_harmonic'): D2_HARMONIC,
    ('criteria', 'd2_sidak_bound'): D2_SIDAK,
    ('criteria', 'rc_identity_rtol'): RD_IDENTITY_RTOL,
    ('overlap', 'estimate_rtol'): RD_OVERLAP_RTOL,
    ('overlap', 't_atol'): RD_OVERLAP_T_ATOL,
}


def _same(got, want) -> bool:
    """Equality of a config value with the card's: numbers by float value
    (bool excluded), lists and dicts elementwise, strings exactly."""
    if isinstance(want, bool) or isinstance(got, bool):
        return type(got) is type(want) and got == want
    if isinstance(want, (int, float)):
        return isinstance(got, (int, float)) and float(got) == float(want) and \
            (not isinstance(want, int) or isinstance(got, int))
    if isinstance(want, list):
        return isinstance(got, list) and len(got) == len(want) and \
            all(_same(g, w) for g, w in zip(got, want))
    if isinstance(want, dict):
        return isinstance(got, dict) and set(got) == set(want) and \
            all(_same(got[k], want[k]) for k in want)
    return got == want


def load_closed_loop(path) -> dict:
    """The RD config (format msrnoise-msre-void-closed-loop/1): unknown and
    missing keys refused, every setting equal to the card's (section I)."""
    p = Path(path)
    if not p.is_absolute():
        p = (_REPO / p) if not p.exists() else p.resolve()
    try:
        raw = p.read_bytes()
        cfg = yaml.safe_load(raw)
    except (OSError, yaml.YAMLError) as exc:
        raise UsageError(f'closed-loop config {_scrub(str(path))}: unreadable: {exc}') from exc
    for where, req in _CL_KEYS.items():
        obj = cfg if where is None else (cfg or {}).get(where)
        _keys(obj, where or 'closed-loop config', req)
    if cfg['format'] != CLOSED_LOOP_FORMAT:
        raise UsageError(f'closed-loop config format must be {CLOSED_LOOP_FORMAT!r}')
    for k in ('name', 'description', 'note'):
        _text(cfg[k], k)
    _text(cfg['background']['snr_note'], 'background.snr_note')
    for (sec, key), want in _CL_FIXED.items():
        got = cfg[sec][key]
        if not _same(got, want):
            raise UsageError(f'closed-loop config {sec}.{key} must be {want!r} (card section I), '
                             f'got {got!r}')
    for sec, key in (('model', 'config_sha256'), ('model', 'script_sha256'),
                     ('rc_record', 'result_sha256'), ('rc_record', 'manifest_sha256'),
                     ('printed', 'sha256')):
        _hex64(cfg[sec][key], f'{sec}.{key}')
    try:
        rel = p.resolve().relative_to(_REPO.resolve()).as_posix()
    except ValueError:
        rel = None
    return dict(cfg=cfg, sha256=_sha256_bytes(raw), path=rel or _scrub(str(p)), abspath=str(p))


def rd_grid() -> dict:
    """The record grid and the harmonic bins: f0/fs = 1/256 exactly, so
    harmonic n sits on FFT bin 128 n of the N-sample record and on Welch bin
    8 n of a 2048-sample segment."""
    fs, f0 = Fraction(RD_FS).limit_denominator(1000), F0
    if float(fs) != RD_FS:
        raise RuntimeError('fs is not 32/5')
    div = fs / f0                      # samples per period
    if div.denominator != 1:
        raise RuntimeError('fs/f0 is not an integer')
    div = int(div)
    per_fft = Fraction(RD_N) / div     # periods per record = FFT bin of the fundamental
    per_welch = Fraction(RD_NPERSEG) / div
    if per_fft.denominator != 1 or per_welch.denominator != 1:
        raise RuntimeError('the record or the segment is not a whole number of periods')
    n_all = list(range(1, RD_N_HARMONICS + 1))
    if RD_N_HARMONICS * int(per_fft) >= RD_N // 2:
        raise RuntimeError('a harmonic reaches the Nyquist bin')
    f = [float(F0 * n) for n in n_all]
    return dict(div=div, k_fft=int(per_fft), k_welch=int(per_welch), n=n_all, f_hz=f,
                omega=[2.0 * math.pi * x for x in f])


def rd_replicates(R: int = RD_R, R0: int = 0) -> tuple[int, int]:
    """The admitted (R, R0) pairs (RD2, OQ-G1 (a)); any other is invalid input."""
    pair = (int(R), int(R0))
    if pair not in RD_ADMITTED:
        raise UsageError(f'--replicates {R} --first-replicate {R0}: admitted (R, R0) are '
                         f'{", ".join(str(p) for p in RD_ADMITTED)} (OQ-G1 (a))')
    return pair


def rd_plan(R: int = RD_R, R0: int = 0) -> list:
    """The 2 + 2R units (fixed order): replicates r in [R0, R0 + R) of each study."""
    R, R0 = rd_replicates(R, R0)
    units = [dict(id='gp', kind='gp'), dict(id='d1', kind='d1')]
    for snr, seed in RD_STUDIES:
        for r in range(R0, R0 + R):
            units.append(dict(id=f'snr{_rt_id(snr)}__r{r:02d}', kind='rep', snr=snr, seed=seed,
                              r=r))
    return units


def rd_seeds(seed: int, r: int, R: int = RD_R, R0: int = 0):
    """Replicate r of a study: SeedSequence(seed).spawn(R0 + R)[r].spawn(2) =
    (test record background, no-test record); r in [R0, R0 + R)."""
    import numpy as np
    if not R0 <= r < R0 + R:
        raise ValueError(f'replicate {r} outside [{R0}, {R0 + R})')
    kids = np.random.SeedSequence(seed).spawn(R0 + R)
    s_test, s_notest = kids[r].spawn(2)
    return s_test, s_notest


def rd_signal(G_true):
    """The noise-free test record (2, N): the band-limited sawtooth p(t) =
    -(a/pi) sum_n sin(omega_n t)/n and the flux sum_n Re[G_P(omega_n) c_n
    e^(i omega_n t)], c_n = i a/(pi n), n = 1..127; the phase 2 pi n f0 t_j =
    2 pi ((n j) mod 256)/256 in integer arithmetic."""
    import numpy as np
    g = rd_grid()
    div = g['div']
    G = np.asarray(G_true, dtype=complex)
    if G.shape != (RD_N_HARMONICS,):
        raise ValueError(f'G_P must have shape ({RD_N_HARMONICS},)')
    j = np.arange(RD_N, dtype=np.int64)
    theta = 2.0 * math.pi * np.arange(div, dtype=float) / div
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    p = np.zeros(RD_N)
    x = np.zeros(RD_N)
    for n in g['n']:
        m = (n * j) % div
        amp = RD_A_PSI / (math.pi * n)
        gc = G[n - 1] * (1j * amp)
        s = sin_t[m]
        p -= amp * s
        x += gc.real * cos_t[m] - gc.imag * s
    return np.stack([p, x])


def rd_background(S_b: float, seed):
    """One background record (2, N): synthesize_csd of diag(S_n, S_b), flat,
    one-sided per Hz, on the band (0.005, 3.0) Hz, factor cholesky."""
    import numpy as np
    from msrnoise import synthesis
    fg = synthesis.fft_grid(RD_FS, RD_N)
    f = fg['f_hz']
    nb = int(np.count_nonzero((f >= RD_BAND_HZ[0]) & (f <= RD_BAND_HZ[1])))
    S = np.zeros((nb, 2, 2), dtype=complex)
    S[:, 0, 0] = RD_S_N
    S[:, 1, 1] = S_b
    rec = synthesis.synthesize_csd(S, RD_FS, RD_N, RD_BAND_HZ, seed, factor=RD_FACTOR)
    return rec['x'], rec


def rd_flux_background(G1: complex, snr: float) -> float:
    """S_b = |G_P(omega_1)|^2 a^2/(2 pi^2)/(SNR x 0.0125 cps), per Hz."""
    return abs(G1) ** 2 * RD_A_PSI ** 2 / (2.0 * math.pi ** 2) / (snr * RD_SNR_BW)


def rd_estimates(test, notest) -> dict:
    """The authors' estimators at n = 1..6 on a test record and a no-test
    record (each (2, N): 0 pressure, 1 flux)."""
    import numpy as np
    from msrnoise import synthesis
    g = rd_grid()
    hn = np.asarray(RD_HARMONICS)
    kf = g['k_fft'] * hn
    kw = g['k_welch'] * hn
    X = np.fft.rfft(np.asarray(test, dtype=float), axis=-1)
    Xn = np.fft.rfft(np.asarray(notest, dtype=float), axis=-1)
    line = 2.0 / float(RD_N) ** 2
    L_P = line * np.abs(X[0, kf]) ** 2
    L_N_test = line * np.abs(X[1, kf]) ** 2
    L_N_notest = line * np.abs(Xn[1, kf]) ** 2
    delta_N = L_N_test - L_N_notest
    E1 = delta_N / L_P
    E3 = X[1, kf] / X[0, kf]
    w = synthesis.welch_csd(np.asarray(test, dtype=float), RD_FS, RD_NPERSEG)
    S = w['S_hat'][kw]
    E2 = S[:, 1, 0] / S[:, 0, 0]
    coh = np.abs(S[:, 1, 0]) ** 2 / (S[:, 0, 0].real * S[:, 1, 1].real)
    return dict(harmonics=hn, k_fft=kf, k_welch=kw, f_welch_hz=w['f_hz'][kw],
                L_P=L_P, L_N_test=L_N_test, L_N_notest=L_N_notest, delta_N=delta_N,
                E1=E1, E2=E2, E3=E3, coherence=coh, S_PP=S[:, 0, 0].real,
                S_NN=S[:, 1, 1].real, S_NP=S[:, 1, 0], X_P=X[0, kf], X_N=X[1, kf])


_RD_STATE: dict = {}


def _rd_init(state):
    _RD_STATE.clear()
    _RD_STATE.update(state)


def _rd_execute(u: dict) -> dict:
    import time as _time
    t0 = _time.perf_counter()
    try:
        import numpy as np
        st = _RD_STATE
        notes = {}
        if u['kind'] == 'gp':
            arrays = dict(st['gp'])
        else:
            sig = rd_signal(st['gp']['G_P_true'])
            if u['kind'] == 'd1':
                arrays = rd_estimates(sig, np.zeros_like(sig))
            else:
                S_b = rd_flux_background(st['gp']['G_P_true'][0], u['snr'])
                s_test, s_notest = rd_seeds(u['seed'], u['r'], st.get('R', RD_R),
                                            st.get('R0', 0))
                b_test, rec_t = rd_background(S_b, s_test)
                b_notest, rec_n = rd_background(S_b, s_notest)
                arrays = rd_estimates(sig + b_test, b_notest)
                arrays.update(S_b=S_b, snr=u['snr'])
                notes = dict(blas_kernel=rec_t['seed_record']['blas_kernel'])
        return dict(status='ok', unit=u, arrays=arrays, notes=notes,
                    wall_s=_time.perf_counter() - t0)
    except Exception:
        return dict(status='error', unit=u, error=_scrub(traceback.format_exc()),
                    wall_s=_time.perf_counter() - t0)


def _rd_spawn_text(seed, r, R: int, R0: int) -> str:
    return f'SeedSequence({seed}).spawn({R0 + R})[{r}].spawn(2)'


def _rd_seed_record(u: dict, R: int = RD_R, R0: int = 0) -> dict | None:
    if u['kind'] != 'rep':
        return None
    s_test, s_notest = rd_seeds(u['seed'], u['r'], R, R0)
    return dict(entropy=u['seed'], replicate=u['r'],
                spawn=_rd_spawn_text(u['seed'], u['r'], R, R0),
                test_spawn_key=[int(k) for k in s_test.spawn_key],
                notest_spawn_key=[int(k) for k in s_notest.spawn_key])


def _rd_publish(out: Path, res: dict, base: dict, R: int = RD_R, R0: int = 0) -> None:
    """``<out>/<unit id>/result.npz`` (uncompressed, numeric) then
    ``manifest.json`` (deterministic: no time, host or computed float)."""
    import numpy as np
    u = res['unit']
    dest = out / u['id']
    if dest.exists():
        raise UsageError(f'unit directory exists (append-only): {u["id"]}')
    dest.mkdir(parents=True)
    keys = []
    if res['status'] == 'ok':
        arrays = {}
        for k, v in res['arrays'].items():
            a = np.asarray(v)
            if a.dtype.kind not in 'biufc':
                raise RuntimeError(f'npz member {k} of {u["id"]} is not numeric ({a.dtype})')
            arrays[k] = a
        np.savez(dest / 'result.npz', **arrays)
        keys = sorted(arrays)
    meta = dict(record='rd-closed-loop-unit', schema=RD_SCHEMA, task=RD_TASK, unit=u,
                status=res['status'], npz_keys=keys, seeds=_rd_seed_record(u, R, R0), **base)
    if res['status'] != 'ok':
        meta['error'] = res['error']
    (dest / 'manifest.json').write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n',
                                        encoding='utf-8')


def _rd_gp(MC, lc, M: int) -> dict:
    """K_rho of RC's unit ker__P5__rT0p5 (P5c run_ker, absorption input) at
    the 127 harmonics in one call, and G_P (rc_gp, the library route) at
    the truth alpha0."""
    import numpy as np
    g = rd_grid()
    built = MC.build_flowing(lc['cfg'], M)
    sa = float(built['system'].group_values('sigma_a')[0])
    rho = MC.rho_absorption(built['system'], MC.DELTA_REL * sa)['rho_A']
    u = dict(id='gp', kind='ker', n=M, power_MW=RD_POWER_MW, r_T=RD_R_T, mode='absorption',
             channels='primary')
    mu = _rc_mc_unit(MC, u)
    omega = np.asarray(g['omega'], dtype=float)
    mst = dict(systems={(RC_FUEL, M, None): built}, rho={(RC_FUEL, M, None): rho},
               grids={'gp': (omega, np.ones(omega.size, dtype=bool))})
    arrays, _ = MC.run_ker(mu, mst)
    K = np.asarray(arrays['K_rho'])
    dm = built['derived']
    gp = rc_gp(K, omega, RD_ALPHA0, u_cm_s=dm['u_cm_s'], L_cm=dm['length_cm'])
    S_b = [rd_flux_background(gp['K_aug'][0], snr) for snr, _ in RD_STUDIES]
    return dict(n=np.asarray(g['n']), f_hz=np.asarray(g['f_hz']), omega=omega, K_rho=K,
                G_P_true=gp['K_aug'], G_P_true_closed=gp['closed'], rho_A=rho,
                backward_error=arrays['backward_error'],
                thermal_backward_error=arrays['thermal_backward_error'],
                thermal_above_omega_res=arrays['thermal_above_omega_res'],
                advected_above_omega_res=arrays['advected_above_omega_res'],
                below_verified_band=arrays['below_verified_band'],
                above_verified_band=arrays['above_verified_band'], omega_T=arrays['omega_T'],
                u_cm_s=dm['u_cm_s'], length_cm=dm['length_cm'],
                snr=np.asarray([s for s, _ in RD_STUDIES]), S_b=np.asarray(S_b))


def closed_loop_command(args) -> int:
    sys.dont_write_bytecode = True
    label = os.environ.get('NOISEDT_GW_WORKER_LABEL') or args.host_label
    if args.host_label and os.environ.get('NOISEDT_GW_WORKER_LABEL') and \
            args.host_label != os.environ['NOISEDT_GW_WORKER_LABEL']:
        raise UsageError('--host-label differs from NOISEDT_GW_WORKER_LABEL')
    MC = _p5c()
    try:
        label = MC.check_host_label(label)
    except MC.UsageError as exc:
        raise UsageError(str(exc)) from exc
    cl = load_closed_loop(args.config)
    ccfg = cl['cfg']
    if args.inputs_dir is not None:
        p5c_config = Path(args.inputs_dir) / 'msre_235u.yaml'
    else:
        p5c_config = _REPO / ccfg['model']['config']
    script_p5c = _REPO / ccfg['model']['script']
    try:
        found = dict(config=_sha256_file(p5c_config), script=_sha256_file(script_p5c))
    except OSError as exc:
        raise UsageError(f'pinned input unreadable: {exc}') from exc
    bad = [k for k in ('config', 'script') if found[k] != ccfg['model'][f'{k}_sha256']]
    if bad:
        raise UsageError(f'pinned inputs differ: {bad}')
    smoke = args.cells is not None
    if smoke:
        if args.cells < 16 or args.cells % 4:
            raise UsageError('--cells must be a multiple of 4, >= 16')
        M = int(args.cells)
    else:
        M = RD_MESH
    imported = MC._import_record()
    if not smoke and not imported['msrnoise_from_tree_src']:
        raise UsageError("a run of record needs msrnoise imported from the tree's src/")
    R, R0 = rd_replicates(args.replicates, args.first_replicate)
    units = rd_plan(R, R0)
    plan_count = len(units)     # the gateway's gather: the plan length in every chunk
    if args.chunk is not None:
        units, ci, cn = chunk_units(units, args.chunk)
    else:
        ci, cn = 0, 1
    procs = (args.procs if args.procs is not None
             else int(os.environ.get('NOISEDT_GW_PROCS') or 1))
    if procs < 1:
        raise UsageError('--procs must be >= 1')
    out = _rc_out_dir(args.output_dir)
    ident = tree_identity()
    t_start = _now()
    import time as _time
    t0 = _time.perf_counter()
    lc = MC.load_config(str(p5c_config))
    gp = _rd_gp(MC, lc, M) if units else None
    prep_s = _time.perf_counter() - t0
    script = Path(__file__).resolve()
    # path: the config's name of record; actual_path: the file read (tree-relative or
    # scrubbed), which differs from path when --config names a copy
    pins = dict(closed_loop_config=dict(path=DEFAULT_CLOSED_LOOP, sha256=cl['sha256'],
                                        actual_path=cl['path']),
                p5c_config=dict(path=ccfg['model']['config'], sha256=found['config']),
                p5c_script=dict(path=ccfg['model']['script'], sha256=found['script']))
    # unit manifests carry the judged pins only (TASK-20261128-01 P2, D1): the file
    # read is the job's own path, so units of two sites would differ by it alone
    base = dict(pins=_rd_pins_judged(pins), commit=ident['commit'], tree=ident['tree'],
                script=dict(path='scripts/msre_void_replication.py', sha256=_sha256_file(script)),
                mesh_M=M, smoke=smoke)
    runs, code = [], 0
    state = dict(gp=gp, R=R, R0=R0)
    if procs == 1 or len(units) <= 1:
        _rd_init(state)
        results = (_rd_execute(u) for u in units)
        pool = None
    else:
        import multiprocessing as mp
        pool = mp.get_context('spawn').Pool(min(procs, len(units)), initializer=_rd_init,
                                            initargs=(state,))
        results = pool.imap_unordered(_rd_execute, units, chunksize=1)
    try:
        for res in results:
            _rd_publish(out, res, base, R, R0)
            entry = dict(unit=res['unit']['id'], status=res['status'], wall_s=res['wall_s'])
            entry.update(res.get('notes') or {})
            if res['status'] != 'ok':
                entry['error'] = res['error']
                code = 2
            runs.append(entry)
            print(f'{res["unit"]["id"]} {res["status"]} {res["wall_s"]:.2f}s', flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    from msrnoise import time_domain as _td
    h5 = MC._h5_status(lc['cfg'])
    driver = dict(record='rd-closed-loop-driver', schema=RD_SCHEMA, task=RD_TASK,
                  units=[u['id'] for u in units], unit_count=plan_count,
                  chunk=f'{ci}/{cn}', host_label=label, procs=procs, replicates=R,
                  first_replicate=R0, **_blas_kernel_fields(),
                  environment=_td.environment(), commit=ident['commit'], tree=ident['tree'],
                  tree_dirty=ident['dirty'], dirty_paths=ident['dirty_paths'],
                  inputs=('shipped' if args.inputs_dir else 'tree'), pins=pins, endf_h5=h5,
                  smoke=smoke, mesh_M=M, **imported, started_utc=t_start, finished_utc=_now(),
                  prepare_s=prep_s, wall_s=_time.perf_counter() - t0,
                  runs=sorted(runs, key=lambda r: r['unit']), exit_code=code)
    (out / 'chunk-driver.json').write_text(json.dumps(driver, indent=1, sort_keys=True,
                                                      default=str) + '\n', encoding='utf-8')
    return code


# ---------------------------------------------------------------------------
# closed-loop-summary: completeness, rc_identity, D1, D2 (judged), D3 (reported)
# ---------------------------------------------------------------------------
def _rd_load_runs(directory) -> dict:
    import numpy as np
    d = Path(directory)
    if not d.is_dir():
        raise UsageError(f'run directory not found: {_scrub(str(d))}')
    runs = {}
    for sub in sorted(p for p in d.iterdir() if p.is_dir()):
        mf = sub / 'manifest.json'
        if not mf.is_file():
            continue
        meta = json.loads(mf.read_text(encoding='utf-8'))
        if meta.get('record') != 'rd-closed-loop-unit':
            continue
        arrays = None
        if (sub / 'result.npz').is_file():
            with np.load(sub / 'result.npz', allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
        runs[meta['unit']['id']] = dict(meta=meta, arrays=arrays,
                                        manifest_sha256=_sha256_file(mf))
    if not runs:
        raise UsageError(f'no RD unit in {_scrub(str(d))}')
    return runs


def _rd_rc_record(path, ccfg) -> dict:
    """RC's unit ker__P5__rT0p5__N4096: both files pinned by sha256 (a
    difference is invalid input)."""
    import numpy as np
    d = Path(path) if path else _REPO / RD_RC_UNIT
    res, man = d / 'result.npz', d / 'manifest.json'
    try:
        got = dict(result=_sha256_file(res), manifest=_sha256_file(man))
    except OSError as exc:
        raise UsageError(f'RC record unreadable: {exc}') from exc
    want = dict(result=ccfg['rc_record']['result_sha256'],
                manifest=ccfg['rc_record']['manifest_sha256'])
    if got != want:
        raise UsageError(f'RC record pins differ: {sorted(k for k in got if got[k] != want[k])}')
    with np.load(res, allow_pickle=False) as z:
        arrays = {k: z[k] for k in ('f_hz', 'K_rho')}
    return dict(arrays=arrays, sha256=got, directory=_scrub(str(d.resolve())))


def _t_stat(d) -> dict:
    import numpy as np
    d = np.asarray(d, dtype=float)
    m = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(d.size)
    return dict(mean=m, sd=sd, se=se, t=(m / se if se > 0 else float('inf')), n=int(d.size))


def _table5_spread(cfg) -> dict:
    t = cfg['tables']['tm2318_table5']
    cols = t['columns'][1:]
    rows = t['rows']

    def spread(vals):
        n = len(vals)
        mu = sum(vals) / n
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / (n - 1)) if n > 1 else None
        return dict(n=n, mean=mu, sd=sd, sd_over_mean=None if sd is None else sd / mu,
                    range_over_mean=(max(vals) - min(vals)) / mu, values=vals)

    per_col = {}
    for i, c in enumerate(cols, start=1):
        vals = [_fnum(r[i]) for r in rows if r[i] != DASH]
        per_col[c] = dict(spread(vals), harmonics=[_harmonic(r[0]) for r in rows if r[i] != DASH])
    first = next(r for r in rows if r[0] == '0.025')
    per_model = {}
    for mdl in MODELS:
        vals = [_fnum(first[i]) for i, c in enumerate(cols, start=1) if c.endswith('_' + mdl)
                and first[i] != DASH]
        per_model[mdl] = spread(vals)
    return dict(per_column_over_harmonics=per_col, per_model_at_0p025_over_schemes=per_model,
                unit='vol %', definition='sd with ddof 1; sd/mean and (max - min)/mean')


def _rd_pins_judged(pins):
    """The unit pins without the closed-loop config's ``actual_path`` (recorded,
    not judged: the file read may be a copy of the config of record)."""
    if not isinstance(pins, dict) or not isinstance(pins.get('closed_loop_config'), dict):
        return pins
    out = dict(pins)
    out['closed_loop_config'] = {k: v for k, v in pins['closed_loop_config'].items()
                                 if k != 'actual_path'}
    return out


def _rd_d2_d3(ok: dict, ids_by: dict, G_true, G_ref, vf_ref: float):
    """D2 (judged at R = len(ids)) and the D3 rows over the replicate ids per
    study; returns (D2 check, the five t or None, D3 per study)."""
    import numpy as np
    studies = {}
    for snr, seed in RD_STUDIES:
        ids = ids_by[snr]
        if any(i not in ok for i in ids):
            studies[snr] = None
            continue
        studies[snr] = {k: np.stack([np.asarray(ok[i][k]) for i in ids])
                        for k in ('E1', 'E2', 'E3', 'delta_N', 'coherence', 'L_P')}
    R = len(ids_by[D2_SNR])
    st10 = studies.get(D2_SNR)
    if st10 is None:
        d2 = dict(passed=False, reason='a replicate of the SNR 10 study is missing')
        d2_t = None
    else:
        bound = RD_D2_SIDAK[R]
        i = D2_HARMONIC - 1
        g1 = G_true[i]
        sig = abs(g1) ** 2 * RD_A_PSI ** 2 / (2.0 * math.pi ** 2)
        ds = dict(Re_E2=(st10['E2'][:, i] - g1).real, Im_E2=(st10['E2'][:, i] - g1).imag,
                  Re_E3=(st10['E3'][:, i] - g1).real, Im_E3=(st10['E3'][:, i] - g1).imag,
                  E1_line=st10['delta_N'][:, i] - sig)
        stats = {k: _t_stat(v) for k, v in ds.items()}
        tmax = max(abs(s['t']) for s in stats.values())
        d2_t = {k: s['t'] for k, s in stats.items()}
        d2 = dict(passed=bool(tmax <= bound), max_abs_t=tmax, bound=bound,
                  statistics=stats, snr=D2_SNR, harmonic=D2_HARMONIC, R=R,
                  G_P=[g1.real, g1.imag], signal_line_power=sig,
                  definition='t = mean(d)/(sd(d, ddof 1)/sqrt(R)) for d = Re and '
                             'Im of G_E2 - G_P and G_E3 - G_P, and E1 line-power '
                             'difference minus |G_P|^2 a^2/(2 pi^2); Sidak m = 5, '
                             f'df {R - 1}, two-sided 0.05')
    d3 = {}
    for snr, seed in RD_STUDIES:
        s = studies.get(snr)
        key = f'snr{_rt_id(snr)}'
        if s is None:
            d3[key] = UNAVAILABLE
            continue
        n_rep = len(ids_by[snr])
        per = {}
        for e in RD_ESTIMATORS:
            rows = []
            for j, n in enumerate(RD_HARMONICS):
                if e == 'E1':
                    v = s['E1'][:, j]
                    keep = v >= 0
                    mod = np.sqrt(v[keep])
                else:
                    keep = np.ones(n_rep, dtype=bool)
                    mod = np.abs(s[e][:, j])
                vr = mod / abs(G_ref[j]) * vf_ref / RD_ALPHA0
                mb = mod / abs(G_true[j])
                rows.append(dict(
                    n=n, n_used=int(keep.sum()),
                    void_over_alpha0_mean=float(vr.mean()) if vr.size else None,
                    void_over_alpha0_sd=float(vr.std(ddof=1)) if vr.size > 1 else None,
                    modulus_bias=float(mb.mean() - 1.0) if mb.size else None,
                    modulus_bias_se=(float(mb.std(ddof=1) / math.sqrt(mb.size))
                                     if mb.size > 1 else None)))
            per[e] = rows
        per['coherence_mean'] = [float(x) for x in s['coherence'].mean(axis=0)]
        per['E1_difference_negative_fraction'] = [float(x) for x in
                                                  (s['delta_N'] < 0).mean(axis=0)]
        per['seed'] = seed
        per['S_b_per_hz'] = rd_flux_background(G_true[0], snr)
        d3[key] = per
    return d2, d2_t, d3


def _rd_d3_reading(d3: dict, cfg) -> dict:
    return dict(
        studies=d3, harmonics=list(RD_HARMONICS), table5_spread=_table5_spread(cfg),
        definition=('void_over_alpha0 = |G_e|/|G_P(omega_n; VF_ref)| x VF_ref/alpha0 '
                    '(Eq. (57), from moduli); E1: |G| = sqrt(E1) on replicates with E1 >= 0 '
                    '(n_used); modulus_bias = mean |G_e|/|G_P| - 1; coherence = '
                    '|S_NP|^2/(S_PP S_NN) at Welch bin 8 n (E2); '
                    'E1_difference_negative_fraction = share of replicates with delta_N < 0'),
        note=('Table 5 spread beside: the report ascribes its scatter to the 1/n^2 powers and '
              'to mixing ([2318] p. 39)'))


def rd_scatter(ok: dict, ids_by: dict, G_ref, vf_ref: float) -> dict:
    """``readings_scatter.json`` (RD2, OQ-G4): per replicate the sd/mean of
    V/alpha0 over n = 1..k (sd with ddof 1), k = 3, 4, 5, and the median over
    the replicates; E2 over every replicate, E1 over the replicates whose E1
    is nonnegative at every n <= k (the others counted as dropped)."""
    import numpy as np
    out = {}
    for snr, seed in RD_STUDIES:
        key = f'snr{_rt_id(snr)}'
        ids = ids_by[snr]
        if any(i not in ok for i in ids):
            out[key] = UNAVAILABLE
            continue
        per = {}
        for e in ('E2', 'E1'):
            a = np.stack([np.asarray(ok[i][e]) for i in ids])
            rows = []
            for k in RD_SCATTER_NMAX:
                if e == 'E1':
                    v = a[:, :k].real
                    keep = np.all(v >= 0, axis=1)
                    mod = np.sqrt(v[keep])
                else:
                    keep = np.ones(len(ids), dtype=bool)
                    mod = np.abs(a[:, :k])
                vr = mod / np.abs(np.asarray(G_ref[:k])) * vf_ref / RD_ALPHA0
                ratio = vr.std(axis=1, ddof=1) / vr.mean(axis=1)
                rows.append(dict(n_max=k, harmonics=list(range(1, k + 1)),
                                 n_used=int(keep.sum()), n_dropped=int((~keep).sum()),
                                 median_sd_over_mean=(float(np.median(ratio)) if ratio.size
                                                      else None)))
            per[e] = rows
        per['seed'] = seed
        per['R'] = len(ids)
        out[key] = per
    return dict(
        studies=out,
        definition=('per replicate: sd(V/alpha0, ddof 1)/mean(V/alpha0) over the harmonics n = '
                    '1..n_max, V/alpha0 = |G_e|/|G_P(omega_n; VF_ref)| x VF_ref/alpha0; the '
                    'median over the replicates; E2 over every replicate; E1 (|G| = sqrt(E1)) '
                    'over the replicates with E1 >= 0 at every n <= n_max (n_dropped the '
                    'others)'),
        note='docs/VOID_NOISE.md, level (d), the supplementary computation (RD2, OQ-G4)')


def rd_evaluate(runs: dict, cl: dict, loaded: dict, driver: dict | None, rc_rec: dict,
                R: int = RD_R, R0: int = 0, drivers: list | None = None) -> dict:
    """Judge completeness, rc_identity, D1 and D2 on one run; D3 readings.
    ``drivers`` (the chunk records, validated by ``_rd_chunk_records``)
    replaces ``driver`` when given."""
    import numpy as np
    ccfg = cl['cfg']
    cfg, items = loaded['cfg'], loaded['items']
    checks = {}
    planned = [u['id'] for u in rd_plan(R, R0)]
    missing = [rid for rid in planned if rid not in runs]
    extra = sorted(set(runs) - set(planned))
    errors = sorted(rid for rid, r in runs.items()
                    if r['meta'].get('status') != 'ok' or r['arrays'] is None)
    fails = []
    commits = sorted({str(r['meta'].get('commit')) for r in runs.values()})
    if len(commits) != 1 or commits[0] in ('None', ''):
        fails.append(dict(item='one commit', got=commits))
    smokes = {bool(r['meta'].get('smoke')) for r in runs.values()}
    meshes = {r['meta'].get('mesh_M') for r in runs.values()}
    if len(smokes) != 1 or len(meshes) != 1:
        fails.append(dict(item='one mesh', got=sorted(str(m) for m in meshes)))
    want_pins = None
    scripts = sorted({str((r['meta'].get('script') or {}).get('sha256')) for r in runs.values()})
    if len(scripts) != 1 or scripts[0] == 'None':
        fails.append(dict(item='one script sha256', got=scripts))
    for rid, r in runs.items():
        m = r['meta']
        miss = [k for k in ('pins', 'commit', 'tree', 'script') if not m.get(k)]
        if want_pins is None:
            want_pins = m.get('pins')
        elif _rd_pins_judged(m.get('pins')) != _rd_pins_judged(want_pins):
            miss.append('pins differ between units')
        if m['unit'].get('kind') == 'rep':
            sr = m.get('seeds') or {}
            u = m['unit']
            try:
                study_seed = dict(RD_STUDIES)[float(u['snr'])]
                st, sn = rd_seeds(int(u['seed']), int(u['r']), R, R0)
                if sr.get('test_spawn_key') != [int(k) for k in st.spawn_key] or \
                        sr.get('notest_spawn_key') != [int(k) for k in sn.spawn_key] or \
                        int(u['seed']) != study_seed or sr.get('entropy') != study_seed or \
                        ('spawn' in sr and
                         sr['spawn'] != _rd_spawn_text(study_seed, int(u['r']), R, R0)) or \
                        rid != f'snr{_rt_id(u["snr"])}__r{int(u["r"]):02d}':
                    miss.append('seeds')
            except (KeyError, TypeError, ValueError):
                miss.append('seeds')
        if miss:
            fails.append(dict(unit=rid, missing=miss))
    pin_want = dict(closed_loop_config=dict(path=DEFAULT_CLOSED_LOOP, sha256=cl['sha256']),
                    p5c_config=dict(path=ccfg['model']['config'],
                                    sha256=ccfg['model']['config_sha256']),
                    p5c_script=dict(path=ccfg['model']['script'],
                                    sha256=ccfg['model']['script_sha256']))
    if want_pins is not None and _rd_pins_judged(want_pins) != pin_want:
        fails.append(dict(item='unit pins differ from the config', got=want_pins))
    for drv in (drivers if drivers is not None else [driver]):
        if drv is None:
            fails.append(dict(item='driver record', missing=True))
            continue
        tag = {} if drivers is None else dict(chunk=drv.get('chunk'))
        dmiss = [k for k in ('host_label', 'environment', 'blas_kernel', 'commit')
                 if not drv.get(k)]
        if dmiss:
            fails.append(dict(item='driver record', missing=dmiss, **tag))
        if drv.get('commit') and len(commits) == 1 and drv['commit'] != commits[0]:
            fails.append(dict(item='driver commit', got=drv['commit'], **tag))
    checks['completeness'] = dict(passed=not (missing or errors or extra or fails),
                                  missing_units=missing, unplanned_units=extra,
                                  error_units=errors, failures=fails, n_planned=len(planned))
    ok = {rid: r['arrays'] for rid, r in runs.items() if r['arrays'] is not None}
    g = rd_grid()
    hn = np.asarray(RD_HARMONICS)
    gp = ok.get('gp')
    vf_ref = _fnum(_val(items, ccfg['void']['vf_ref_item'])) / 100.0
    readings, d3, scatter = {}, None, None
    if gp is None:
        for k in ('rc_identity', 'D1', 'D2'):
            checks[k] = dict(passed=False, reason='gp unit missing or without arrays')
        G_true = G_ref = None
    else:
        K = np.asarray(gp['K_rho'])
        omega = np.asarray(gp['omega'])
        G_true = np.asarray(gp['G_P_true'])[hn - 1]
        G_ref_all = rc_gp(K, omega, vf_ref, u_cm_s=float(gp['u_cm_s']),
                          L_cm=float(gp['length_cm']))['K_aug']
        G_ref = G_ref_all[hn - 1]
        # rc_identity
        fr, Kr = rc_rec['arrays']['f_hz'], rc_rec['arrays']['K_rho']
        rows, idok = [], True
        grid_ok = (np.array_equal(np.asarray(gp['f_hz']), np.asarray(g['f_hz'])) and
                   np.array_equal(omega, np.asarray(g['omega'])))
        for n in RD_HARMONICS:
            f = float(F0 * n)
            hit = np.flatnonzero(fr == f)
            if hit.size != 1:
                rows.append(dict(n=n, reason='frequency not in the RC record'))
                idok = False
                continue
            a, b = K[n - 1], Kr[hit[0]]
            rel = float(abs(a - b) / abs(b))
            rows.append(dict(n=n, rel=rel, bitwise=bool(a == b)))
            idok = idok and rel <= RD_IDENTITY_RTOL
        checks['rc_identity'] = dict(passed=bool(idok and grid_ok), tol=RD_IDENTITY_RTOL,
                                     grid_equal=grid_ok, rows=rows,
                                     worst=max((r.get('rel', math.inf) for r in rows),
                                               default=None),
                                     rc_record=dict(directory=rc_rec['directory'],
                                                    sha256=rc_rec['sha256']),
                                     definition='|K_rho(n) - K_rho,RC(n)|/|K_rho,RC(n)|, '
                                                'n = 1..6, per element')
        # D1
        d1 = ok.get('d1')
        if d1 is None:
            checks['D1'] = dict(passed=False, reason='d1 unit missing or without arrays')
        else:
            pw = RD_A_PSI ** 2 / (2.0 * math.pi ** 2 * hn.astype(float) ** 2)
            r_pow = np.abs(np.asarray(d1['L_P']) / pw - 1.0)
            r_e2 = np.abs(np.asarray(d1['E2']) - G_true) / np.abs(G_true)
            r_e3 = np.abs(np.asarray(d1['E3']) - G_true) / np.abs(G_true)
            r_e1 = np.abs(np.asarray(d1['E1']) - np.abs(G_true) ** 2) / np.abs(G_true) ** 2
            mods = dict(E1=np.sqrt(np.asarray(d1['E1'])), E2=np.abs(np.asarray(d1['E2'])),
                        E3=np.abs(np.asarray(d1['E3'])))
            r_v = {e: np.abs(mods[e] / np.abs(G_ref) * vf_ref / RD_ALPHA0 - 1.0)
                   for e in RD_ESTIMATORS}
            parts = dict(power=dict(max=float(r_pow.max()), tol=D1_POWER_RTOL,
                                    per_n=r_pow.tolist()),
                         E1=dict(max=float(r_e1.max()), tol=D1_EST_RTOL, per_n=r_e1.tolist()),
                         E2=dict(max=float(r_e2.max()), tol=D1_EST_RTOL, per_n=r_e2.tolist()),
                         E3=dict(max=float(r_e3.max()), tol=D1_EST_RTOL, per_n=r_e3.tolist()),
                         **{f'void_{e}': dict(max=float(r_v[e].max()), tol=D1_VOID_RTOL,
                                              per_n=r_v[e].tolist()) for e in RD_ESTIMATORS})
            for v in parts.values():
                v['passed'] = bool(np.isfinite(v['max']) and v['max'] <= v['tol'])
            checks['D1'] = dict(passed=all(v['passed'] for v in parts.values()), parts=parts,
                                coherence=np.asarray(d1['coherence']).tolist(),
                                definition='per harmonic n = 1..6: |L_P/(a^2/(2 pi^2 n^2)) - '
                                           '1|; |E - G_P|/|G_P| (E2, E3), |E1 - |G_P|^2|/'
                                           '|G_P|^2; |V_e/alpha0 - 1| with Eq. (57) at VF_ref')
        # D2 and D3
        ids_by = {snr: [f'snr{_rt_id(snr)}__r{r:02d}' for r in range(R0, R0 + R)]
                  for snr, _ in RD_STUDIES}
        checks['D2'], d2_t, d3 = _rd_d2_d3(ok, ids_by, G_true, G_ref, vf_ref)
        readings['D3'] = _rd_d3_reading(d3, cfg)
        readings['d2_t'] = d2_t
        if (R, R0) != (RD_R, 0):
            sub = {snr: [i for i in ids if int(i.rsplit('__r', 1)[1]) < RD_SUBSET_R]
                   for snr, ids in ids_by.items()}
            if all(len(v) == RD_SUBSET_R for v in sub.values()):
                _, s_t, s_d3 = _rd_d2_d3(ok, sub, G_true, G_ref, vf_ref)
                readings['subset_r64'] = dict(
                    D3=_rd_d3_reading(s_d3, cfg), d2_t=s_t, R=RD_SUBSET_R,
                    definition='D3 and d2_t over the replicates r < 64 alone (the R = 64 '
                               "record's replicates under OQ-G1 (a))")
            else:
                readings['subset_r64'] = UNAVAILABLE
        scatter = rd_scatter(ok, ids_by, G_ref, vf_ref)
    gp_info = None
    if gp is not None:
        gp_info = dict(G_P_true_n1_6=[[float(z.real), float(z.imag)] for z in G_true],
                       G_P_ref_n1_6=[[float(z.real), float(z.imag)] for z in G_ref],
                       VF_ref=vf_ref, alpha0=RD_ALPHA0,
                       backward_error_max=float(np.max(gp['backward_error'])),
                       thermal_backward_error_max=float(np.max(gp['thermal_backward_error'])),
                       omega_T_rad_s=float(gp['omega_T']),
                       thermal_above_omega_res=dict(
                           count=int(np.asarray(gp['thermal_above_omega_res'], dtype=bool).sum()),
                           first_n=next((int(n) for n, fl in zip(np.asarray(gp['n']), np.asarray(
                               gp['thermal_above_omega_res'], dtype=bool)) if fl), None)),
                       S_b_per_hz={f'snr{_rt_id(s)}': float(b) for s, b in
                                   zip(np.asarray(gp['snr']), np.asarray(gp['S_b']))})
    smoke = any(bool(r['meta'].get('smoke')) for r in runs.values()) or \
        any(r['meta'].get('mesh_M') != RD_MESH for r in runs.values())
    passed = all(c['passed'] for c in checks.values())
    return dict(checks=checks, passed=passed, readings=readings, gp=gp_info, smoke=smoke,
                scatter=scatter, R=R, R0=R0,
                estimates={rid: {e: a[e] for e in RD_ESTIMATORS} for rid, a in ok.items()
                           if rid != 'gp'})


def rd_overlap(main: dict, other: dict) -> dict:
    """Each unit's three estimates per element within 1e-9 relative, the
    five D2 t within 1e-6, every verdict identical (card I)."""
    import numpy as np
    rows, fails = [], []
    worst = 0.0
    for rid, est in sorted(main['estimates'].items()):
        o = other['estimates'].get(rid)
        if o is None:
            fails.append(dict(unit=rid, reason='missing in the overlap run'))
            continue
        for e in RD_ESTIMATORS:
            a, b = np.asarray(est[e]), np.asarray(o[e])
            if a.shape != b.shape:
                fails.append(dict(unit=rid, estimator=e, reason='shape differs'))
                continue
            with np.errstate(divide='ignore', invalid='ignore'):
                rel = np.where(a == b, 0.0, np.abs(b - a) / np.abs(a))
            m = float(np.max(rel))
            worst = max(worst, m)
            if not m <= RD_OVERLAP_RTOL:
                fails.append(dict(unit=rid, estimator=e, max_rel=m))
    extra = sorted(set(other['estimates']) - set(main['estimates']))
    if extra:
        fails.append(dict(unplanned_in_overlap=extra))
    ta, tb = main['readings'].get('d2_t'), other['readings'].get('d2_t')
    tdiff = None
    if ta is None or tb is None:
        fails.append(dict(item='D2 t unavailable'))
    else:
        tdiff = {k: abs(ta[k] - tb[k]) for k in RD_D2_STATS}
        if not all(v <= RD_OVERLAP_T_ATOL for v in tdiff.values()):
            fails.append(dict(item='D2 t', diff=tdiff))
    va = {k: v['passed'] for k, v in main['checks'].items()}
    vb = {k: v['passed'] for k, v in other['checks'].items()}
    if va != vb:
        fails.append(dict(item='verdicts differ', main=va, overlap=vb))
    return dict(passed=not fails, estimate_rtol=RD_OVERLAP_RTOL, t_atol=RD_OVERLAP_T_ATOL,
                worst_estimate_rel=worst, t_abs_diff=tdiff, n_units=len(main['estimates']),
                failures=fails,
                rule='each unit\'s E1, E2, E3 at n = 1..6 per element within 1e-9 relative, the '
                     'five D2 t within 1e-6, every verdict identical (card I)')


def _rd_chunk_records(files: list, R: int, R0: int) -> list:
    """The chunk records of a farmed run (RD2): ``chunk-driver.json`` or the
    gateway's ``chunk-manifest.json``, one per chunk i/N, each i of 0..N-1
    exactly once, one commit, tree, kernel (the gateway's probed kernel, else
    the driver's) and environment ``h8`` (the gateway's; none for a
    driver record), each chunk's units the i-th contiguous block of the plan
    at (R, R0), so the units are disjoint with the plan as their union. Any
    breach is invalid input."""
    plan = rd_plan(R, R0)
    recs, idents, seen = [], set(), {}
    for f in files:
        fp = Path(f)
        if not fp.is_file():
            raise UsageError(f'chunk record not found: {_scrub(str(fp))}')
        try:
            drv = _rc_driver_record(fp, None)
        except (OSError, ValueError) as exc:
            raise UsageError(f'chunk record {_scrub(str(fp))} unreadable: {exc}') from exc
        name = _scrub(str(fp))
        if not isinstance(drv, dict) or drv.get('record') != 'rd-closed-loop-driver':
            raise UsageError(f'chunk record {name}: not a closed-loop driver record')
        m = re.fullmatch(r'(\d+)/(\d+)', str(drv.get('chunk') or ''))
        if not m:
            raise UsageError(f'chunk record {name}: no chunk i/N')
        i, N = int(m.group(1)), int(m.group(2))
        gw = drv.get('gateway')
        if gw is not None:
            if (gw.get('chunk_index'), gw.get('chunks')) != (i, N) and \
                    gw.get('chunk_index') is not None:
                raise UsageError(f'chunk record {name}: gateway chunk '
                                 f'{gw.get("chunk_index")}/{gw.get("chunks")} differs from the '
                                 f"driver's {i}/{N}")
            kernel, h8 = gw.get('kernel_probed'), gw.get('env_h8')
            if not kernel or not h8:
                raise UsageError(f'chunk record {name}: no probed kernel or environment h8')
        else:
            kernel, h8 = drv.get('blas_kernel'), None
        ident = (drv.get('commit'), drv.get('tree'), kernel, h8, N,
                 int(drv.get('replicates', RD_R)), int(drv.get('first_replicate', 0)),
                 bool(drv.get('smoke')), drv.get('mesh_M'))
        if not ident[0] or not ident[1] or not ident[2]:
            raise UsageError(f'chunk record {name}: no commit, tree or kernel')
        if (ident[5], ident[6]) != (R, R0):
            raise UsageError(f'chunk record {name}: replicates {ident[5]}, first replicate '
                             f'{ident[6]} differ from --replicates {R} --first-replicate {R0}')
        if i in seen:
            raise UsageError(f'chunk {i}/{N} given twice ({seen[i]}, {name})')
        seen[i] = name
        idents.add(ident)
        want = [u['id'] for u in chunk_units(plan, f'{i}/{N}')[0]]
        if list(drv.get('units') or []) != want:
            raise UsageError(f'chunk record {name}: its units are not block {i}/{N} of the plan '
                             f'at R = {R}, R0 = {R0}')
        recs.append(drv)
    if len(idents) != 1:
        raise UsageError('the chunk records differ in commit, tree, kernel, h8, chunk count, '
                         'replicates or mesh (a foreign chunk)')
    N = next(iter(idents))[4]
    missing = sorted(set(range(N)) - set(seen))
    if missing:
        raise UsageError(f'chunk records missing: {", ".join(f"{i}/{N}" for i in missing)}')
    union = [rid for d in sorted(recs, key=lambda d: int(d['chunk'].split('/')[0]))
             for rid in d['units']]
    if union != [u['id'] for u in plan] or len(set(union)) != len(union):
        raise UsageError('the chunk units are not disjoint with the plan as their union')
    return sorted(recs, key=lambda d: int(d['chunk'].split('/')[0]))


def rd_partial_overlap(main_runs: dict, main: dict, oruns: dict, odriver: dict | None,
                       spec: str, cl: dict, loaded: dict, driver, drivers, rc_rec: dict) -> dict:
    """The overlap of one chunk (RD2, ``--overlap-chunk i/N``): the overlap's
    units must be block i/N of the plan; each unit's E1, E2, E3 per element
    within 1e-9 relative (``gp``: K_rho and G_P_true); the main run judged
    again with the overlap's units substituted for the cluster's: the five
    D2 t within 1e-6 of the main's, every verdict identical, and rc_identity
    (``gp``) and D1 (``d1``) passing when the chunk holds them."""
    import numpy as np
    R, R0 = main['R'], main['R0']
    want = [u['id'] for u in chunk_units(rd_plan(R, R0), spec)[0]]
    if sorted(oruns) != sorted(want):
        raise UsageError(f'--overlap-runs holds other units than chunk {spec} of the plan')
    if odriver is not None:
        och = odriver.get('chunk')
        if och is not None and och != spec:
            raise UsageError(f"the overlap driver's chunk {och} is not --overlap-chunk {spec}")
        gw = odriver.get('gateway') or {}
        if gw.get('chunk_index') is not None and \
                f'{gw.get("chunk_index")}/{gw.get("chunks")}' != spec:
            raise UsageError(f"the overlap record's gateway chunk is not --overlap-chunk {spec}")
    fails, worst = [], 0.0

    def rel_max(a, b):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            return None
        with np.errstate(divide='ignore', invalid='ignore'):
            rel = np.where(a == b, 0.0, np.abs(b - a) / np.abs(a))
        return float(np.max(rel)) if rel.size else 0.0

    for rid in want:
        o, mrun = oruns[rid], main_runs.get(rid)
        if o['arrays'] is None or o['meta'].get('status') != 'ok':
            fails.append(dict(unit=rid, reason='errored in the overlap run'))
            continue
        if mrun is None or mrun['arrays'] is None:
            fails.append(dict(unit=rid, reason='missing in the main run'))
            continue
        keys = ('K_rho', 'G_P_true') if rid == 'gp' else RD_ESTIMATORS
        for e in keys:
            m = rel_max(mrun['arrays'][e], o['arrays'][e])
            if m is None:
                fails.append(dict(unit=rid, estimator=e, reason='shape differs'))
                continue
            worst = max(worst, m)
            if not m <= RD_OVERLAP_RTOL:
                fails.append(dict(unit=rid, estimator=e, max_rel=m))
    if odriver is None:
        fails.append(dict(item='overlap driver record', missing=True))
    sub = dict(main_runs)
    sub.update(oruns)
    sres = rd_evaluate(sub, cl, loaded, driver, rc_rec, R=R, R0=R0, drivers=drivers)
    ta, tb = main['readings'].get('d2_t'), sres['readings'].get('d2_t')
    tdiff = None
    if ta is None or tb is None:
        fails.append(dict(item='D2 t unavailable'))
    else:
        tdiff = {k: abs(ta[k] - tb[k]) for k in RD_D2_STATS}
        if not all(v <= RD_OVERLAP_T_ATOL for v in tdiff.values()):
            fails.append(dict(item='D2 t', diff=tdiff))
    va = {k: v['passed'] for k, v in main['checks'].items()}
    vb = {k: v['passed'] for k, v in sres['checks'].items()}
    if va != vb:
        fails.append(dict(item='verdicts differ', main=va, overlap=vb))
    for rid, chk in (('gp', 'rc_identity'), ('d1', 'D1')):
        if rid in oruns and not sres['checks'][chk]['passed']:
            fails.append(dict(item=f'{chk} with the overlap\'s {rid}', passed=False))
    return dict(passed=not fails, mode='partial', chunk=spec, units=want,
                estimate_rtol=RD_OVERLAP_RTOL, t_atol=RD_OVERLAP_T_ATOL,
                worst_estimate_rel=worst, t_abs_diff=tdiff, n_units=len(want),
                substituted_checks=vb, failures=fails,
                rule=('the overlap of one chunk: each unit\'s E1, E2, E3 at n = 1..6 (gp: K_rho, '
                      'G_P_true) per element within 1e-9 relative; the run judged with the '
                      "overlap's units substituted: the five D2 t within 1e-6 of the main's, "
                      'every verdict identical, rc_identity and D1 passing when the chunk holds '
                      'gp and d1 (RD2)'))


def closed_loop_summary_command(args) -> int:
    out = _fresh_output(args.output_dir)
    cl = load_closed_loop(args.config)
    ccfg = cl['cfg']
    loaded = load_printed(ccfg['printed']['path'])
    if loaded['sha256'] != ccfg['printed']['sha256']:
        raise UsageError('the transcription differs from its pin')
    R, R0 = rd_replicates(args.replicates, args.first_replicate)
    if args.chunk_records and args.driver_record:
        raise UsageError('--chunk-records and --driver-record exclude each other')
    if args.overlap_chunk and not args.overlap_runs:
        raise UsageError('--overlap-chunk needs --overlap-runs')
    if args.overlap_chunk:
        chunk_units(rd_plan(R, R0), args.overlap_chunk)     # the spec is i/N
    rc_rec = _rd_rc_record(args.rc_record, ccfg)
    drivers = _rd_chunk_records(args.chunk_records, R, R0) if args.chunk_records else None
    if args.overlap_chunk and drivers is not None:
        n_main = int(drivers[0]['chunk'].split('/')[1])
        n_over = int(args.overlap_chunk.split('/')[1])
        if n_over != n_main:
            raise UsageError(f'--overlap-chunk {args.overlap_chunk}: the chunk records farm '
                             f'the run in {n_main} chunks, not {n_over}')
    runs = _rd_load_runs(args.runs)
    driver = None if drivers is not None else _rc_driver_record(args.driver_record, args.runs)
    res = rd_evaluate(runs, cl, loaded, driver, rc_rec, R=R, R0=R0, drivers=drivers)
    overlap = None
    if args.overlap_runs and args.overlap_chunk:
        oruns = _rd_load_runs(args.overlap_runs)
        odriver = _rc_driver_record(args.overlap_driver_record, args.overlap_runs)
        overlap = rd_partial_overlap(runs, res, oruns, odriver, args.overlap_chunk, cl, loaded,
                                     driver, drivers, rc_rec)
        overlap.update(overlap_driver=_driver_kernel_view(odriver or {},
                                                          ('host_label', 'blas_kernel')))
    elif args.overlap_runs:
        oruns = _rd_load_runs(args.overlap_runs)
        odriver = _rc_driver_record(args.overlap_driver_record, args.overlap_runs)
        ores = rd_evaluate(oruns, cl, loaded, odriver, rc_rec, R=R, R0=R0)
        overlap = rd_overlap(res, ores)
        overlap.update(overlap_checks_passed=ores['passed'],
                       overlap_driver=_driver_kernel_view(odriver or {},
                                                          ('host_label', 'blas_kernel')))
        if not ores['passed']:
            overlap['failures'].append(dict(overlap_checks_failed=sorted(
                k for k, v in ores['checks'].items() if not v['passed'])))
            overlap['passed'] = False
    passed = res['passed'] and (overlap is None or overlap['passed'])
    ident = tree_identity()
    script = Path(__file__).resolve()
    out.mkdir(parents=True, exist_ok=False)
    drv_keys = ('host_label', 'blas_kernel', 'environment', 'procs', 'commit', 'tree',
                'tree_dirty', 'chunk', 'gateway', 'source', 'source_sha256', 'started_utc',
                'finished_utc', 'wall_s', 'exit_code', 'endf_h5', 'smoke', 'mesh_M')
    drv_summary = None
    if driver is not None:
        drv_summary = _driver_kernel_view(driver, drv_keys)
    chunk_summary = None
    if drivers is not None:
        chunk_summary = [_driver_kernel_view(d, drv_keys) for d in drivers]
    summary = dict(record='rd-summary', schema=RD_SCHEMA, task=RD_TASK, checks=res['checks'],
                   passed=passed, overlap=overlap, of_record=not res['smoke'], G_P=res['gp'],
                   driver=drv_summary,
                   runs=dict(directory=_scrub(str(Path(args.runs).resolve())),
                             unit_manifests={rid: r['manifest_sha256']
                                             for rid, r in sorted(runs.items())}),
                   settings=dict(fs_hz=RD_FS, N=RD_N, a_psi=RD_A_PSI, f0_cps=str(F0),
                                 n_harmonics=RD_N_HARMONICS, band_hz=list(RD_BAND_HZ),
                                 S_n=RD_S_N, snr_bandwidth_cps=RD_SNR_BW, R=R,
                                 studies=[dict(snr=s, seed=e) for s, e in RD_STUDIES],
                                 nperseg=RD_NPERSEG, factor=RD_FACTOR, mesh=RD_MESH,
                                 power_MW=RD_POWER_MW, r_T=RD_R_T),
                   stand_ins=dict(void_model='M-C1 (uniform quasi-static compression), G2',
                                  void_coefficient_per_unit_void_fraction=RC_A_V,
                                  pressure_psia=RC_P0_PSIA, detector='core-average power (P5c)',
                                  snr_note=ccfg['background']['snr_note']))
    if (R, R0) != (RD_R, 0):
        summary['settings']['first_replicate'] = R0
    if chunk_summary is not None:
        summary['chunk_records'] = chunk_summary
    raw_s = (json.dumps(summary, indent=1, sort_keys=True, default=float) + '\n').encode()
    (out / 'summary.json').write_bytes(raw_s)
    body = dict(record='rd-readings', schema=RD_SCHEMA, task=RD_TASK, readings=res['readings'])
    raw_r = (json.dumps(body, indent=1, sort_keys=True, default=float) + '\n').encode()
    (out / 'readings.json').write_bytes(raw_r)
    body_s = dict(record='rd-readings-scatter', schema=RD_SCHEMA, task=RD_TASK, R=R,
                  first_replicate=R0, scatter=res['scatter'])
    raw_sc = (json.dumps(body_s, indent=1, sort_keys=True, default=float) + '\n').encode()
    (out / 'readings_scatter.json').write_bytes(raw_sc)
    manifest = dict(
        schema=RD_SCHEMA, task=RD_TASK, subcommand='closed-loop-summary', created_utc=_now(),
        config=dict(path=cl['path'], sha256=cl['sha256'], format=CLOSED_LOOP_FORMAT),
        printed=dict(path=loaded['path'], sha256=loaded['sha256']),
        rc_record=dict(directory=rc_rec['directory'], sha256=rc_rec['sha256']),
        commit=ident['commit'], tree=ident['tree'], dirty=ident['dirty'],
        dirty_paths=ident['dirty_paths'],
        script=dict(path=_scrub(str(script)), sha256=_sha256_file(script)),
        runs=_scrub(str(Path(args.runs).resolve())),
        overlap_runs=(_scrub(str(Path(args.overlap_runs).resolve())) if args.overlap_runs
                      else None),
        msrnoise_model_values_seen=True, of_record=not res['smoke'], passed=passed,
        checks={k: v['passed'] for k, v in res['checks'].items()},
        overlap_passed=None if overlap is None else overlap['passed'],
        python=platform.python_version(),
        chunk_records=(None if drivers is None else
                       [dict(chunk=d.get('chunk'), source=d.get('source'),
                             sha256=d.get('source_sha256')) for d in drivers]),
        overlap_chunk=args.overlap_chunk, replicates=R, first_replicate=R0,
        artifacts={'summary.json': _sha256_bytes(raw_s), 'readings.json': _sha256_bytes(raw_r),
                   'readings_scatter.json': _sha256_bytes(raw_sc)})
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, sort_keys=True) + '\n',
                                       encoding='utf-8')
    for k, v in res['checks'].items():
        print(f'{k}: {"pass" if v["passed"] else "FAIL"}')
    if overlap is not None:
        print(f'overlap: {"pass" if overlap["passed"] else "FAIL"}')
    print(f'record: {_scrub(str(out))}')
    return 0 if passed else 1


# ===========================================================================
# command
# ===========================================================================
def _fresh_output(path) -> Path:
    p = Path(path).resolve()
    if '00runs' not in p.parts:
        raise UsageError(f'--output-dir must lie under a 00runs/ directory: {_scrub(str(p))}')
    if p.exists():
        raise UsageError(f'--output-dir exists (outputs are append-only): {_scrub(str(p))}')
    return p


def arithmetic_command(args) -> int:
    out = _fresh_output(args.output_dir)
    loaded = load_printed(args.config)
    sources = check_sources(loaded['cfg'], args.sources_dir)
    readings = compute_readings(loaded)
    ident = tree_identity()
    script = Path(__file__).resolve()
    out.mkdir(parents=True, exist_ok=False)
    body = dict(schema=SCHEMA, task=TASK, config=dict(path=loaded['path'], sha256=loaded['sha256']),
                conventions=dict(
                    interval_rule='[s - q/2, s + q/2], q the unit of the last printed digit; '
                                  'consistent within rounding = closed intersection',
                    d='(recomputed midpoint - printed midpoint) / printed midpoint',
                    qualified='about/approximately/almost values are exact points; their '
                              'comparisons carry no word',
                    pi_enclosure=[str(PI_LO), str(PI_HI)],
                    negative_printed='used by magnitude'),
                readings=readings)
    raw = (json.dumps(body, indent=1, sort_keys=True, ensure_ascii=False) + '\n').encode()
    (out / 'readings.json').write_bytes(raw)
    manifest = dict(
        schema=SCHEMA, task=TASK, subcommand='arithmetic', created_utc=_now(),
        config=dict(path=loaded['path'], sha256=loaded['sha256'],
                    format=loaded['cfg']['format']),
        sources=sources, commit=ident['commit'], tree=ident['tree'], dirty=ident['dirty'],
        dirty_paths=ident['dirty_paths'],
        script=dict(path=_scrub(str(script)), sha256=_sha256_file(script)),
        msrnoise_model_values_seen=False,
        python=platform.python_version(),
        artifacts={'readings.json': _sha256_bytes(raw)},
        headline=readings['headline']['words'])
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, sort_keys=True,
                                                  ensure_ascii=False) + '\n')
    print(readings['headline']['words'])
    print(f'record: {_scrub(str(out))}')
    return 0


def _rd_replicate_args(p) -> None:
    p.add_argument('--replicates', type=int, default=RD_R, metavar='R',
                   help=f'replicates per study (default {RD_R}; admitted (R, R0): '
                        f'{", ".join(str(x) for x in RD_ADMITTED)})')
    p.add_argument('--first-replicate', type=int, default=0, metavar='R0',
                   help='the first replicate r (default 0): replicate r in [R0, R0 + R) is '
                        'SeedSequence(e).spawn(R0 + R)[r].spawn(2)')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog='msre_void_replication.py',
        description='Replication of the MSRE void-fraction measurement (card TASK-20261025-07, '
                    'phases RA, RB, RC and RD: the printed inputs and the inference arithmetic; '
                    'refits on the digitized figures; the msrnoise estimate; the closed loop). '
                    'arithmetic, refit: exit 0 record written, 2 invalid input or any other '
                    'error. model, summary: exit 0 every judged V-C passes, 1 one fails (records '
                    'written), 2 invalid input or any other error. closed-loop: exit 0 every '
                    'unit ran, 2 invalid input or any error. closed-loop-summary: exit 0 '
                    'completeness, rc_identity, D1, D2 (and the overlap) pass, 1 one fails '
                    '(records written), 2 invalid input or any other error.')
    sub = parser.add_subparsers(dest='command', required=True)
    ar = sub.add_parser('arithmetic', help='readings A1-A8 of the printed inputs (level a)')
    ar.add_argument('--config', default=DEFAULT_PRINTED,
                    help=f'the transcription (default {DEFAULT_PRINTED})')
    ar.add_argument('--output-dir', required=True, help='fresh directory under 00runs/')
    ar.add_argument('--sources-dir', default=None,
                    help='directory holding ORNL-TM-2315.pdf and ORNL-TM-2318.pdf: their '
                         'sha256 is checked against the pins')
    rf = sub.add_parser('refit', help='readings B1-B8 of the digitized figures (level b, RB)')
    rf.add_argument('--config', default=DEFAULT_PRINTED,
                    help=f'the transcription (default {DEFAULT_PRINTED})')
    rf.add_argument('--digitized-dir', default=DEFAULT_DIGITIZED,
                    help=f'the seven digitized YAMLs (default {DEFAULT_DIGITIZED})')
    rf.add_argument('--output-dir', required=True, help='fresh directory under 00runs/')
    rf.add_argument('--sources-dir', default=None,
                    help='directory holding ORNL-TM-2315.pdf and ORNL-TM-2318.pdf: their '
                         'sha256 is checked against the pins')
    md = sub.add_parser(
        'model', help='the msrnoise model run of level (c) (RC): 13 units, farmable')
    md.add_argument('--config', default=DEFAULT_MODEL,
                    help=f'the RC model config (default {DEFAULT_MODEL})')
    md.add_argument('--output-dir', required=True,
                    help="fresh directory under 00runs/ (or the gateway's {out})")
    md.add_argument('--host-label', default=None,
                    help='a description of the host, never its name (NOISEDT_GW_WORKER_LABEL '
                         "when set; the literal 'owl' accepted)")
    md.add_argument('--chunk', default=None,
                    help='i/N: the i-th (0-based) of N contiguous blocks of the 13 units')
    md.add_argument('--procs', type=int, default=None,
                    help='processes (default NOISEDT_GW_PROCS or 1)')
    md.add_argument('--inputs-dir', default=None,
                    help='shipped copies msre_235u.yaml, msre_printed.yaml, msre_digitized/ '
                         '(sha256 checked against the pins)')
    md.add_argument('--cells', type=int, default=None,
                    help='a smoke run at M = N (and N/2) cells, never of record')
    sm = sub.add_parser('summary', help='judge V-C1..V-C9 and write the readings R1-R7 (RC)')
    sm.add_argument('--config', default=DEFAULT_MODEL,
                    help=f'the RC model config (default {DEFAULT_MODEL})')
    sm.add_argument('--runs', required=True, help='directory of the model units')
    sm.add_argument('--driver-record', default=None,
                    help='chunk-driver.json or the gateway chunk-manifest.json (default '
                         '<runs>/chunk-driver.json, else <runs>/chunk-manifest.json)')
    sm.add_argument('--overlap-runs', default=None,
                    help="the overlap rerun's units: every K_rho within 1e-9 relative and "
                         'every word of R1-R7 identical')
    sm.add_argument('--overlap-driver-record', default=None,
                    help="the overlap rerun's chunk-driver.json or chunk-manifest.json "
                         '(default as for --driver-record in the overlap directory, else the '
                         "chunk-manifest.json one level above a gateway 'outputs' directory)")
    sm.add_argument('--output-dir', required=True, help='fresh directory under 00runs/')
    cl = sub.add_parser(
        'closed-loop', help='the closed loop of level (d) (RD): 2 + 2R units (130 at the '
                            'default R = 64), farmable')
    cl.add_argument('--config', default=DEFAULT_CLOSED_LOOP,
                    help=f'the RD config (default {DEFAULT_CLOSED_LOOP})')
    cl.add_argument('--output-dir', required=True,
                    help="fresh directory under 00runs/ (or the gateway's {out})")
    cl.add_argument('--host-label', default=None,
                    help='a description of the host, never its name (NOISEDT_GW_WORKER_LABEL '
                         "when set; the literal 'owl' accepted)")
    cl.add_argument('--chunk', default=None,
                    help='i/N: the i-th (0-based) of N contiguous blocks of the 2 + 2R '
                         'units')
    cl.add_argument('--procs', type=int, default=None,
                    help='processes (default NOISEDT_GW_PROCS or 1)')
    cl.add_argument('--inputs-dir', default=None,
                    help='shipped copy msre_235u.yaml (sha256 checked against the pin)')
    cl.add_argument('--cells', type=int, default=None,
                    help='a smoke run with G_P at N cells, never of record')
    _rd_replicate_args(cl)
    cs = sub.add_parser('closed-loop-summary',
                        help='judge completeness, rc_identity, D1, D2 and write D3 (RD)')
    cs.add_argument('--config', default=DEFAULT_CLOSED_LOOP,
                    help=f'the RD config (default {DEFAULT_CLOSED_LOOP})')
    cs.add_argument('--runs', required=True, help='directory of the closed-loop units')
    cs.add_argument('--driver-record', default=None,
                    help='chunk-driver.json or the gateway chunk-manifest.json (default '
                         '<runs>/chunk-driver.json, else <runs>/chunk-manifest.json)')
    cs.add_argument('--rc-record', default=None,
                    help=f"RC's unit directory (default <tree>/{RD_RC_UNIT}; both files "
                         'pinned by sha256)')
    cs.add_argument('--overlap-runs', default=None,
                    help="the overlap rerun's units: each unit's E1, E2, E3 within 1e-9 "
                         'relative, the five D2 t within 1e-6, every verdict identical')
    cs.add_argument('--overlap-driver-record', default=None,
                    help="the overlap rerun's chunk-driver.json or chunk-manifest.json")
    cs.add_argument('--chunk-records', nargs='+', default=None, metavar='FILE',
                    help='the chunk records of a farmed run (chunk-driver.json or the '
                         "gateway's chunk-manifest.json), chunks i/N each once, one commit, "
                         'tree, probed kernel and h8, units disjoint with the plan as their '
                         'union (else exit 2); excludes --driver-record')
    cs.add_argument('--overlap-chunk', default=None, metavar='i/N',
                    help='--overlap-runs holds chunk i/N only (with --chunk-records, N '
                         'their chunk count, else exit 2): each unit within 1e-9 '
                         "relative, the five D2 t with the overlap's units substituted within "
                         '1e-6, every verdict identical')
    _rd_replicate_args(cs)
    cs.add_argument('--output-dir', required=True, help='fresh directory under 00runs/')
    args = parser.parse_args(argv)
    try:
        if args.command in ('model', 'closed-loop'):
            gw_t = os.environ.get('NOISEDT_GW_THREADS') or '1'
            for name in RC_SIX_THREAD_VARS:      # before numpy is imported (P5c convention)
                os.environ[name] = gw_t
            os.environ['PYTHONDONTWRITEBYTECODE'] = '1'   # writes only under the output
            if args.command == 'closed-loop':
                return closed_loop_command(args)
            return model_command(args)
        if args.command == 'closed-loop-summary':
            return closed_loop_summary_command(args)
        if args.command == 'summary':
            return summary_command(args)
        if args.command == 'refit':
            return refit_command(args)
        return arithmetic_command(args)
    except UsageError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    except Exception:
        traceback.print_exc()
        return 2


if __name__ == '__main__':
    sys.exit(main())
