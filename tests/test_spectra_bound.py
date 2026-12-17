"""P2 (B148) of card TASK-20261024-04: the magnitude bound of the spectral
checks.

Rule R2, as the card states it: ``spectra.check_csd`` and the input check of
``spectra.propagate_csd`` refuse a finite ``(F, m, m)`` stack that holds an
entry whose modulus exceeds ``b_m = DBL_MAX/(4m)``, m the stack's own matrix
size, decided in scaled real arithmetic (``x = Re s 2^-1021``,
``y = Im s 2^-1021``, ``r = sqrt(x*x + y*y)``, over iff ``r > b_m 2^-1021``,
each multiply, the add and the square root one float64 operation; no
``np.abs``, no ``np.hypot``). The bound runs in ``check_csd`` after the finite
check (unchanged, still first and still unindexed) and before ``scales``, and
in ``propagate_csd``'s inner ``check`` after the shape/finite test and before
``scales``, at both of its call sites (S_q, then the product, then S_e). The
refusal names the smallest over-bound frequency index, the bound and m; an
entry exactly ``b_m`` on an axis (``r = beta``) is accepted.

Rows (the card's preregistered table, base decisions as stated there):

* B1a-B1g: the review's matrix ``1.5e308 [[1+1j, 0.5], [0.5, 1-1j]]`` (each
  part finite, modulus 2.1e308) through ``check_csd`` (name ``CSD``),
  ``propagate_csd`` as S_q and as S_e, ``detector_spectra`` (whose base
  refusal is the Hermitian one, because the base's ``abs`` overflows and its
  tolerance is infinite), ``explicit_csd`` (``explicit CSD``), ``white_csd``
  (``white level``) and ``lowpass_csd`` (``low-pass level``).
* B2: ``1e308 * ones(2, 2)``, whose eigenvalue 2e308 overflows; B3: the valid
  1 x 1 ``1e308``; B4: ``b_1`` on the axis, accepted; B5: ``2.0**1022``, the
  next double above ``b_1``, refused.
* B6: four bins, a non-Hermitian bin 0 and over-bound bins 2 and 3: the
  smallest over-bound index (2) is named, not the last (3). B7: a NaN bin 3
  and an over-bound bin 1: still ``must be finite``, so the bound runs after
  the finite check.
* B8: the same decision and index in the C-ordered, reversed, Fortran-ordered
  and ``numpy.repeat(..., 2, axis=0)[::2]`` layouts.
* B9: ``0.9999 b_2`` on the diagonals and ``0.5 b_2`` off them: Hermitian,
  positive semidefinite, accepted and returned as the caller's own object,
  byte for byte. B10: ``3e307`` on the diagonals, above ``b_2`` and below
  ``b_1``. B11: ``b_2`` on the diagonals and ``0.8 b_2 (1+1j)`` off them (each
  part below ``b_2``, modulus 1.13 ``b_2``, not PSD): the base says positive
  semidefinite, the tip says bounded.
* B12: a ``tmp_path`` copy of the tracked ``configs/noise/
  flowing_slab_2g_groups.yaml`` (``base_case`` absolute, the card's level
  matrix and ``level_imag``): ``config.load_noise_sim`` raises ``ConfigError``
  naming the bound, and ``run_noise`` on that YAML exits 2 with the message on
  stderr. The base loader accepts it (asserted by patching the base function
  in for the duration of one call).
* X1 (this module's own row): a three-mode S_q seen by two detectors, so the
  message must carry ``m = 3``, the stack's own size, not the detectors' 2.
* X2 and X3 (this module's own rows): propagate_csd's S_e stack is judged with
  its own size (2 detectors) while S_q keeps its 3 modes, and the result of
  ``propagate_csd`` is checked by ``check_csd`` under the name
  ``detector CSD S_y`` and gains the bound there (K S_q K^H over the bound with
  both inputs inside it).
* X4 (this module's own row, from the review's REV-013b1db-02): a kernel
  entry of 1e308 (above ``b_2``) with an S_q far inside the bound, so the
  product ``K S_q K^H`` is 1e306 I2 — finite and inside ``b_2``. Rule R2
  bounds the CSD stacks, not the kernel, so base and tip accept alike; a
  variant that bounds the kernel as well refuses this call and nothing else
  in the module does.

G2.1 also compares the tip's check with ``synthesis._over_bound``, the rule of
record for the same bound since ``dc95be7``: the two must decide every entry
alike for the same m, on the rows, on the edge set and on the random stacks.
The edge set is ``tests/test_synthesis.py::_edge_entries`` with
``_edge_stack`` (imported read-only, that module is not edited): m = 1, 2, 3,
each entry at frequency index 5 of a 16-bin stack, decided as the
transcription here and, outside the two-ulp band ``b_m (1 -+ 2^-51)``, as
exact rational arithmetic.

G2.2 (no side effect): every accepted row and 100 stacks from
``numpy.random.default_rng(20261025)`` (F 1 to 64, m 1 to 8, per bin
``S = c A A^H`` with A complex normal and c so that ``max|S| = 0.5 b_m``)
are returned by ``check_csd`` as the caller's own complex128 object in C and
in Fortran order, the input's bytes are unchanged, and ``propagate_csd``
returns the base function's result byte for byte on the same stacks (as S_q,
with one complex K per stack from the same generator; base and tip in the same
process, so the same BLAS kernel).

Two rows are the argument for the two mutants the card expects to survive the
preregistered rows. Both are legitimate Hermitian bins whose off-diagonal
entry lies within a few ulps of ``b_m``, inside the stated band where the
transcription is the reference:

* the entries of ``_SQUARED_ROWS`` are accepted by the rule while the
  squared comparison ``x*x + y*y > beta*beta`` refuses them, so a check
  written that way is not the rule's decision (this refutes the equivalence
  argued in the implementer's mutant list, which reported 0 mismatches in
  8000 samples);
* the entries of ``_ABS_ROWS`` are strictly below ``b_m`` in exact arithmetic
  (accepting is the exact answer) while numpy's ``abs``, on this host, rounds
  them up across ``b_m``. That last fact is host dependent and is therefore
  NOT asserted here (the layout probe lives in the test author's scratch
  record); what is asserted is the rule's decision, which is host
  independent.

References derived here, not read from the implementation or from the
planner's or implementer's probes:

* ``b_m`` from exact rational arithmetic (``Fraction`` to float, the double
  nearest ``DBL_MAX/(4m)``), the decision in Python floats with ``math.sqrt``
  (``own_over_float``), exact arithmetic with the stated band
  (``own_over_exact``), and the message text built from this module's own
  ``b_m`` (``own_message``);
* the base module is ``git show <BASE>:src/msrnoise/spectra.py`` written into
  ``tmp_path`` and exec'd as a module (never imported from the tree).

Every row is decided in two halves, so a shallow checkout (no base commit in
the history, as in CI) keeps the tip decisions: the tip half (this module's
transcription and the tip's decision and message) runs without the base
fixture; the base half needs it and skips alone (the same holds for the B12
loader pair and the X4 byte-equality test).

Opt-in: ``MSRNOISE_GUARDS2_FULL=1`` raises the random-stack count from 100 to
1000 and the single-entry agreement sweep from 300 to 5000 entries. Every
gate has its default subset; nothing else changes.

Not asserted here: the Hermitian tolerance's own last bits (out of scope in
the card), any bit across two different BLAS kernels, and the internal
arithmetic of the helper beyond its decisions and messages.
"""
from __future__ import annotations

import math
import os
import random
import subprocess
import sys
import types
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from msrnoise import config
from msrnoise import spectra as sp
from msrnoise import synthesis as sy

BASE = '4786be588f922abd90b0d7b87e5cc55a07d8ea84'   # base of 0965dcb (P2)
ROOT = Path(__file__).resolve().parents[1]
FULL = os.environ.get('MSRNOISE_GUARDS2_FULL') == '1'
DBL_MAX = float(np.finfo(float).max)
SCALE = 2.0**-1021                     # the rule's exact scale
ROUND_BAND = Fraction(1, 2**51)        # the stated two-ulp band of b_m
N_STACKS = 1000 if FULL else 100       # G2.2 random stacks
N_ENTRIES = 5000 if FULL else 300      # G2.1 single-entry agreement sweep


# --------------------------------------------------------------------------
# my own transcription of rule R2
# --------------------------------------------------------------------------

def own_bound(m: int) -> float:
    """b_m = DBL_MAX/(4m), the double nearest, from exact rational arithmetic
    (Fraction to float rounds to nearest)."""
    return float(Fraction(DBL_MAX)/(4*m))


def own_over_float(z: complex, m: int) -> bool:
    """The rule's decision in Python floats (IEEE double, each operation
    rounded to nearest, no fused multiply-add): x = Re z 2^-1021,
    y = Im z 2^-1021, r = math.sqrt(x*x + y*y); True iff r > b_m 2^-1021."""
    x = float(z.real)*SCALE
    y = float(z.imag)*SCALE
    return math.sqrt(x*x+y*y) > own_bound(m)*SCALE


def own_over_exact(z: complex, m: int):
    """Exact arithmetic with the rule's stated rounding band: True when
    |z| > b_m (1 + 2^-51), False when |z| < b_m (1 - 2^-51), None inside the
    band, where the rounding of r decides and only the transcription is the
    reference."""
    b = Fraction(own_bound(m))
    a2 = Fraction(float(z.real))**2+Fraction(float(z.imag))**2
    if a2 > (b*(1+ROUND_BAND))**2:
        return True
    if a2 < (b*(1-ROUND_BAND))**2:
        return False
    return None


def own_first_bad(stack):
    """('finite', None) when some entry of the stack has a NaN or an infinity
    in a part, the finite check running first over the whole array and
    unindexed; else ('bounded', k) at the smallest frequency index k that
    holds an entry over the bound; else None."""
    s = np.asarray(stack, dtype=complex)
    m = s.shape[1]
    if not all(math.isfinite(float(z.real)) and math.isfinite(float(z.imag))
               for z in s.reshape(-1)):
        return 'finite', None
    for k in range(s.shape[0]):
        for z in s[k].reshape(-1):
            if own_over_float(complex(z), m):
                return 'bounded', k
    return None


def own_message(name: str, k: int, m: int) -> str:
    """The refusal text of rule R2, with this module's own b_m."""
    return (f'{name} must be bounded (frequency index {k}: an entry whose '
            f'modulus exceeds b_m = DBL_MAX/(4m) = {own_bound(m)!r} with m = {m})')


def _squared_over(z: complex, m: int) -> bool:
    """The comparison without the square root, x*x + y*y > beta*beta, i.e.
    the form one of the card's mutants takes: NOT the rule's decision."""
    beta = own_bound(m)*SCALE
    x = float(z.real)*SCALE
    y = float(z.imag)*SCALE
    return x*x+y*y > beta*beta


# --------------------------------------------------------------------------
# the base module: git show into tmp_path, exec'd (never imported from a tree)
# --------------------------------------------------------------------------

def _clean_env():
    """os.environ without any GIT_* key (TASK-20261007-03)."""
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@pytest.fixture(scope='module')
def base_spectra(tmp_path_factory):
    """``src/msrnoise/spectra.py`` of the base commit, written into
    ``tmp_path`` and exec'd as a module (skipped without git history, as the
    other base-copy fixtures of the suite)."""
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'show',
                            f'{BASE}:src/msrnoise/spectra.py'],
                           capture_output=True, text=True, timeout=120,
                           env=_clean_env())
    except (OSError, subprocess.SubprocessError):
        pytest.skip('git unavailable')
    if p.returncode != 0:
        pytest.skip(f'base commit {BASE} not in this history: {p.stderr.strip()[:200]}')
    path = tmp_path_factory.mktemp('p2_base')/'spectra_base.py'
    path.write_text(p.stdout, encoding='utf-8')
    src = path.read_text(encoding='utf-8')
    assert '_check_bounded' not in src, 'the base file must not hold the bound'
    mod = types.ModuleType('spectra_base_p2')
    exec(compile(src, '<base spectra.py>', 'exec'), mod.__dict__)
    return mod


# --------------------------------------------------------------------------
# outcome helpers
# --------------------------------------------------------------------------

def _call(call, module):
    """('accepted', result) or ('refused', message) of one row's call."""
    try:
        return 'accepted', call(module)
    except ValueError as exc:
        return 'refused', str(exc)


def _outcome(fn, *args, **kwargs):
    """('accepted', result) or ('refused', message) of one direct call."""
    try:
        return 'accepted', fn(*args, **kwargs)
    except ValueError as exc:
        return 'refused', str(exc)


def _expected(spec):
    """The outcome a row's expectation tuple stands for; the bound's text is
    built from this module's own b_m, never from the implementation's."""
    kind = spec[0]
    if kind == 'accepted':
        return 'accepted', None
    if kind == 'bounded':
        return 'refused', own_message(spec[1], spec[2], spec[3])
    if kind == 'finite':
        return 'refused', f'{spec[1]} must be finite'
    if kind == 'hermitian':
        return 'refused', f'{spec[1]} must be Hermitian (frequency index {spec[2]})'
    if kind == 'psd':
        return 'refused', f'{spec[1]} must be positive semidefinite (frequency index {spec[2]})'
    raise AssertionError(spec)


def _assert_outcome(got, spec, what):
    exp = _expected(spec)
    assert got[0] == exp[0], (what, got[0], exp[0])
    if exp[0] == 'refused':
        assert got[1] == exp[1], (what, got[1], exp[1])


# --------------------------------------------------------------------------
# the card's rows (B1a-B12) and this module's own rows X1-X4
# --------------------------------------------------------------------------

def _b1m():
    """1.5e308 [[1+1j, 0.5], [0.5, 1-1j]] as one frequency; a fresh array, so
    a mutant that writes into its input cannot poison a later row."""
    return (1.5e308*np.array([[1+1j, 0.5], [0.5, 1-1j]]))[None]


def _i2():
    return np.eye(2, dtype=complex)[None]


def _b6():
    s = np.tile(2.0*np.eye(2, dtype=complex), (4, 1, 1))
    s[0, 0, 1] = 1.0                      # bin 0 not Hermitian
    s[2, 0, 0] = 1e308                    # bin 2 over the bound
    s[3, 1, 1] = 1e308                    # bin 3 over the bound
    return s


def _b7():
    s = np.tile(2.0*np.eye(2, dtype=complex), (4, 1, 1))
    s[1, 0, 0] = 1e308                    # over the bound at bin 1
    s[3, 1, 1] = np.nan                   # not finite at bin 3
    return s


def _b8(order):
    s = np.tile(2.0*np.eye(2, dtype=complex), (3, 1, 1))
    s[1, 0, 1] = 1.3e308*(1+1j)
    s[1, 1, 0] = np.conj(s[1, 0, 1])
    if order == 'C':
        return np.ascontiguousarray(s)
    if order == 'F':
        return np.asfortranarray(s)
    if order == 'reversed':
        return s[::-1]
    if order == 'view':
        return np.repeat(s, 2, axis=0)[::2]
    raise AssertionError(order)


def _b9():
    b2 = own_bound(2)
    return np.array([[[0.9999*b2, 0.5*b2], [0.5*b2, 0.9999*b2]]], dtype=complex)


def _b11():
    b2 = own_bound(2)
    z = 0.8*b2*(1+1j)
    return np.array([[[b2, z], [np.conj(z), b2]]], dtype=complex)


def _x1_sq():
    """A three-mode S_q seen by two detectors: its over-bound entry is at
    (0, 0), so the message must say m = 3, the stack's own size."""
    s = 1.5e308*np.array([[1+1j, 0.5, 0.0], [0.5, 1-1j, 0.0], [0.0, 0.0, 1.0]])
    return s[None]


def _x1_kernel():
    return np.eye(3, dtype=complex)[:2][None]


def _x2_sq():
    """S_q of X2: three modes, every entry far inside the bound."""
    return 1e-200*np.eye(3, dtype=complex)[None]


def _x2_se():
    """S_e of X2: two detectors, over b_2 (and over b_3 as well, but its own
    size is what the message must name)."""
    return (1.5e308*np.array([[1+1j, 0.5], [0.5, 1-1j]]))[None]


def _x3_call(M):
    """X3: K S_q K^H itself over the bound (4e307 on the diagonal) with both
    inputs inside it, so the refusal comes from check_csd on the result."""
    k = (2.0e157*np.eye(2, dtype=complex))[None]
    q = (1e-7*np.eye(2, dtype=complex))[None]
    return _outcome(M.detector_spectra, k, 2*np.pi*np.array([1.0]), q)


def _x4_kernel():
    """X4: a kernel entry of 1e308, above b_2 = 2.247e307 (and above b_3 as
    well); the rule does not bound the kernel, so this is accepted."""
    return (1e308*np.eye(2, dtype=complex))[None]


def _x4_sq():
    """S_q of X4: 1e-310 on the diagonal, far inside the bound, so the
    product 1e306 I2 stays finite and inside b_2."""
    return (1e-310*np.eye(2, dtype=complex))[None]


# id: call(module), the stack that reaches the bound check (None when the
# row's point is not the bound), this module's transcription of that stack,
# the base outcome, the tip outcome.
ROWS = {
    'B1a': dict(call=lambda M: _outcome(M.check_csd, _b1m()), stack=_b1m,
                own=('bounded', 0), base=('accepted',), tip=('bounded', 'CSD', 0, 2)),
    'B1b': dict(call=lambda M: _outcome(M.propagate_csd, 1e-200*_i2(), _b1m()),
                stack=_b1m, own=('bounded', 0), base=('accepted',),
                tip=('bounded', 'CSD', 0, 2)),
    'B1c': dict(call=lambda M: _outcome(M.propagate_csd, _i2(), _i2(), _b1m()),
                stack=_b1m, own=('bounded', 0), base=('accepted',),
                tip=('bounded', 'CSD', 0, 2)),
    'B1d': dict(call=lambda M: _outcome(M.detector_spectra, 1e-200*_i2(),
                                       2*np.pi*np.array([1.0]), _b1m()),
                stack=_b1m, own=('bounded', 0),
                base=('hermitian', 'detector CSD S_y', 0),
                tip=('bounded', 'CSD', 0, 2)),
    'B1e': dict(call=lambda M: _outcome(M.explicit_csd, np.array([1.0]), _b1m()),
                stack=_b1m, own=('bounded', 0), base=('accepted',),
                tip=('bounded', 'explicit CSD', 0, 2)),
    'B1f': dict(call=lambda M: _outcome(M.white_csd, np.array([1.0]), _b1m()[0]),
                stack=_b1m, own=('bounded', 0), base=('accepted',),
                tip=('bounded', 'white level', 0, 2)),
    'B1g': dict(call=lambda M: _outcome(M.lowpass_csd, np.array([1.0]), _b1m()[0], 1.0),
                stack=_b1m, own=('bounded', 0), base=('accepted',),
                tip=('bounded', 'low-pass level', 0, 2)),
    'B2': dict(call=lambda M: _outcome(M.check_csd, 1e308*np.ones((1, 2, 2))),
               stack=lambda: 1e308*np.ones((1, 2, 2)), own=('bounded', 0),
               base=('accepted',), tip=('bounded', 'CSD', 0, 2)),
    'B3': dict(call=lambda M: _outcome(M.check_csd, [[[1e308]]]),
               stack=lambda: np.array([[[1e308]]], dtype=complex),
               own=('bounded', 0), base=('accepted',),
               tip=('bounded', 'CSD', 0, 1)),
    'B4': dict(call=lambda M: _outcome(M.check_csd,
                                       np.array([[[complex(own_bound(1), 0.0)]]])),
               stack=lambda: np.array([[[complex(own_bound(1), 0.0)]]]), own=None,
               base=('accepted',), tip=('accepted',)),
    'B5': dict(call=lambda M: _outcome(M.check_csd, [[[2.0**1022]]]),
               stack=lambda: np.array([[[2.0**1022]]], dtype=complex),
               own=('bounded', 0), base=('accepted',),
               tip=('bounded', 'CSD', 0, 1)),
    'B6': dict(call=lambda M: _outcome(M.check_csd, _b6()), stack=_b6,
               own=('bounded', 2), base=('hermitian', 'CSD', 0),
               tip=('bounded', 'CSD', 2, 2)),
    'B7': dict(call=lambda M: _outcome(M.check_csd, _b7()), stack=_b7,
               own=('finite', None), base=('finite', 'CSD'), tip=('finite', 'CSD')),
    'B8 C': dict(call=lambda M: _outcome(M.check_csd, _b8('C')), stack=lambda: _b8('C'),
                 own=('bounded', 1), base=('accepted',),
                 tip=('bounded', 'CSD', 1, 2)),
    'B8 F': dict(call=lambda M: _outcome(M.check_csd, _b8('F')), stack=lambda: _b8('F'),
                 own=('bounded', 1), base=('accepted',),
                 tip=('bounded', 'CSD', 1, 2)),
    'B8 reversed': dict(call=lambda M: _outcome(M.check_csd, _b8('reversed')),
                        stack=lambda: _b8('reversed'), own=('bounded', 1),
                        base=('accepted',), tip=('bounded', 'CSD', 1, 2)),
    'B8 view': dict(call=lambda M: _outcome(M.check_csd, _b8('view')),
                    stack=lambda: _b8('view'), own=('bounded', 1),
                    base=('accepted',), tip=('bounded', 'CSD', 1, 2)),
    'B9': dict(call=lambda M: _outcome(M.check_csd, _b9()), stack=_b9, own=None,
               base=('accepted',), tip=('accepted',)),
    'B10': dict(call=lambda M: _outcome(M.check_csd, [[[3e307, 0], [0, 3e307]]]),
                stack=lambda: np.array([[[3e307, 0.0], [0.0, 3e307]]], dtype=complex),
                own=('bounded', 0), base=('accepted',),
                tip=('bounded', 'CSD', 0, 2)),
    'B11': dict(call=lambda M: _outcome(M.check_csd, _b11()), stack=_b11,
                own=('bounded', 0), base=('psd', 'CSD', 0),
                tip=('bounded', 'CSD', 0, 2)),
    'X1': dict(call=lambda M: _outcome(M.propagate_csd, _x1_kernel(), _x1_sq()),
               stack=_x1_sq, own=('bounded', 0), base=('accepted',),
               tip=('bounded', 'CSD', 0, 3)),
    # X2: the S_e stack is judged with its own size (2 detectors), the S_q
    # stack with its own (3 modes)
    'X2': dict(call=lambda M: _outcome(M.propagate_csd, _x1_kernel(), _x2_sq(),
                                       _x2_se()),
               stack=_x2_se, own=('bounded', 0), base=('accepted',),
               tip=('bounded', 'CSD', 0, 2)),
    # X3: the result of propagate_csd is checked by check_csd under the name
    # 'detector CSD S_y' and gains the bound; the stack is the product
    # 4e307 I2, the implementation's own arithmetic, so no transcription of
    # it is claimed here (its decision is over b_2 by 1.8x either way)
    'X3': dict(call=_x3_call, stack=lambda: None, own=None, base=('accepted',),
               tip=('bounded', 'detector CSD S_y', 0, 2)),
    # X4 (REV-013b1db-02): the kernel holds an entry over b_2 while S_q is
    # far inside the bound; the rule bounds the three CSD stacks, not the
    # kernel, so both ends accept (the stack below is the S_q; the product
    # 1e306 I2 is inside b_2 either way). A variant that bounds the kernel
    # refuses this call and nothing else here does
    'X4': dict(call=lambda M: _outcome(M.propagate_csd, _x4_kernel(), _x4_sq()),
               stack=_x4_sq, own=None, base=('accepted',), tip=('accepted',)),
}
ROW_IDS = list(ROWS)


@pytest.mark.parametrize('row_id', ROW_IDS)
def test_row_tip_decision_and_message(row_id):
    """G2.1, the tip half (needs no base fixture, so a shallow checkout
    keeps every tip decision): the row decided and messaged at the tip
    exactly as the card states it, with the bound's text built here from
    this module's own b_m, and the tip's decision equal to this module's
    transcription of the stack that reaches the bound check (X3's stack is
    the implementation's own product, so only its decision and its name are
    claimed)."""
    row = ROWS[row_id]
    stack = row['stack']()
    if stack is not None:
        own = own_first_bad(stack)
        assert own == row['own'], (row_id, own, row['own'])
        if own is not None and own[0] == 'bounded':
            assert row['tip'][0] == 'bounded' and own[1] == row['tip'][2], \
                (row_id, own, row['tip'])

    _assert_outcome(row['call'](sp), row['tip'], f'{row_id} tip')


@pytest.mark.parametrize('row_id', ROW_IDS)
def test_row_base_decision_and_message(row_id, base_spectra):
    """G2.1, the base half: the row decided at the base commit exactly as
    the card states it (this half alone skips without the base commit in
    the git history)."""
    row = ROWS[row_id]
    with warnings.catch_warnings():
        # the base's vacuous acceptance: abs overflows, the tolerance is
        # infinite, and numpy says so in allclose and in the eigvalsh solve
        warnings.simplefilter('ignore')
        got_base = row['call'](base_spectra)
    _assert_outcome(got_base, row['base'], f'{row_id} base')


def test_row_message_texts_are_the_cards():
    """G2.1, word for word: the two texts the card prints (B1a at m = 2 and
    B3 at m = 1), as literals, so a wrong repr, a missing unit or a changed
    arithmetic description is caught even if the helper above were wrong."""
    assert own_message('CSD', 0, 2) == (
        'CSD must be bounded (frequency index 0: an entry whose modulus '
        'exceeds b_m = DBL_MAX/(4m) = 2.2471164185778946e+307 with m = 2)')
    assert own_message('CSD', 0, 1) == (
        'CSD must be bounded (frequency index 0: an entry whose modulus '
        'exceeds b_m = DBL_MAX/(4m) = 4.4942328371557893e+307 with m = 1)')
    assert own_bound(1) == float.fromhex('0x1.fffffffffffffp+1021') == 0.25*DBL_MAX
    assert own_bound(2) == float.fromhex('0x1.fffffffffffffp+1020')


@pytest.mark.parametrize('row_id,make', (
    ('B4', lambda: np.array([[[complex(own_bound(1), 0.0)]]])),
    ('B9', _b9),
))
def test_accepted_rows_are_returned_unwritten(row_id, make):
    """G2.2, every accepted row: check_csd returns the caller's own
    complex128 object and writes nothing into it, in C and in Fortran
    order."""
    for order in ('C', 'F'):
        a = make()
        a = np.ascontiguousarray(a) if order == 'C' else np.asfortranarray(a)
        assert a.dtype == np.complex128
        before = a.tobytes()
        out = sp.check_csd(a)
        assert out is a, (row_id, order)
        assert a.tobytes() == before, (row_id, order)


# --------------------------------------------------------------------------
# X4: the kernel is not bounded (REV-013b1db-02)
# --------------------------------------------------------------------------

def test_x4_the_kernel_is_not_bounded():
    """X4, tip half: the kernel entry (1e308) lies above b_2 and far above
    b_3, yet the call is accepted — rule R2 bounds the S_q, the product and
    the S_e stacks, not the kernel — and the product K S_q K^H = 1e306 I2
    is finite, inside b_2, and itself passes check_csd. The verifier's
    mutant O1 (a bound on the kernel) refuses this call; nothing else in
    this module gives it a kernel over its own bound."""
    k, q = _x4_kernel(), _x4_sq()
    assert abs(complex(k[0, 0, 0])) > own_bound(2)
    assert own_first_bad(q) is None
    kind, res = _outcome(sp.propagate_csd, k, q)
    assert kind == 'accepted', res
    assert res.shape == (1, 2, 2)
    assert np.all(np.isfinite(res))
    for i in (0, 1):
        assert res[0, i, i] == pytest.approx(1e306, rel=1e-9), (i, res)
        assert abs(res[0, i, i]) < own_bound(2)
    assert res[0, 0, 1] == 0.0 and res[0, 1, 0] == 0.0
    assert sp.check_csd(res) is res


def test_x4_base_accepts_and_equals_the_tip(base_spectra):
    """X4, base half: the base's unguarded arithmetic accepts the same call
    and returns the tip's result byte for byte (one kernel and one S_q per
    call, base and tip in the same process, so the same BLAS kernel)."""
    k, q = _x4_kernel(), _x4_sq()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        base_res = base_spectra.propagate_csd(k, q)
    tip_res = sp.propagate_csd(k, q)
    assert np.all(np.isfinite(base_res))
    assert base_res.tobytes() == tip_res.tobytes()


# --------------------------------------------------------------------------
# G2.1: the edge set of tests/test_synthesis.py
# --------------------------------------------------------------------------

@pytest.fixture(scope='module')
def edge_helpers():
    """``_edge_entries`` and ``_edge_stack`` of ``tests/test_synthesis.py``,
    imported read-only (that module is never edited)."""
    mod = sys.modules.get('test_synthesis')
    if mod is None:
        sys.path.insert(0, str(ROOT/'tests'))
        try:
            import test_synthesis as mod
        finally:
            sys.path.remove(str(ROOT/'tests'))
    return mod._edge_entries, mod._edge_stack


@pytest.mark.parametrize('m', (1, 2, 3))
def test_g21_edge_set(m, edge_helpers):
    """G2.1, the edge set: at frequency index 5 of a 16-bin stack, each entry
    of ``_edge_entries(m)`` is refused (naming b_m, m and index 5) or
    accepted as this module's transcription decides, and as exact arithmetic
    decides wherever the entry lies outside the band b_m (1 -+ 2^-51); inside
    it, and on the axis entry exactly b_m (r = beta, accepted), only the
    transcription is the reference. check_csd and propagate_csd (an identity
    kernel, so S_q is the whole check) decide alike."""
    edge_entries, edge_stack = edge_helpers
    kernel = np.tile(np.eye(m, dtype=complex), (16, 1, 1))
    for where, z, refused in edge_entries(m):
        s = edge_stack(16, m, 5, where, z)
        own = own_first_bad(s)
        assert own == (('bounded', 5) if refused else None), (m, where, z, own)
        exact = own_over_exact(z, m)
        if exact is not None:
            assert exact == refused, (m, where, z, exact)
        else:
            # inside the band: the rule alone decides, and an axis entry at
            # exactly b_m is accepted
            assert own_over_float(z, m) == refused, (m, where, z)
        if refused:
            want = own_message('CSD', 5, m)
            got = _call(lambda M: M.check_csd(s), sp)
            assert got == ('refused', want), (m, where, got)
            got = _call(lambda M: M.propagate_csd(kernel, s), sp)
            assert got == ('refused', want), (m, where, got)
        else:
            assert _call(lambda M: M.check_csd(s), sp)[0] == 'accepted', (m, where)
            assert _call(lambda M: M.propagate_csd(kernel, s), sp)[0] == 'accepted', \
                (m, where)


def test_g21_the_new_check_and_synthesis_over_bound_agree_on_the_edge_set(
        edge_helpers):
    """G2.1: with the same m the new check and ``synthesis._over_bound`` (the
    bound of record since ``dc95be7``) decide every entry alike, here on the
    whole edge set of m = 1, 2 and 3: the first index the new check refuses
    at is the first bin ``_over_bound`` marks."""
    edge_entries, edge_stack = edge_helpers
    for m in (1, 2, 3):
        beta = sy._magnitude_bound(m)*sy._BOUND_SCALE
        assert sy._magnitude_bound(m) == own_bound(m), m
        for where, z, refused in edge_entries(m):
            s = edge_stack(16, m, 5, where, z)
            over = sy._over_bound(s, beta)
            assert over.shape == (16,), (m, where)
            first = int(np.flatnonzero(over)[0]) if over.any() else None
            assert first == (5 if refused else None), (m, where, z, first)
            assert _first_refused_index(s) == first, (m, where, z)


def _first_refused_index(stack):
    """The frequency index the tip's own bound check refuses at, or None
    (rule R2 item 4's single helper; the rows above prove check_csd and
    propagate_csd call it)."""
    try:
        sp._check_bounded(np.asarray(stack, dtype=complex), 'probe')
    except ValueError as exc:
        msg = str(exc)
        assert 'must be bounded (frequency index ' in msg, msg
        return int(msg.split('frequency index ', 1)[1].split(':', 1)[0])
    return None


def test_g21_single_entries_agree_with_synthesis_over_bound():
    """G2.1: every entry alike, one entry at a time: N_ENTRIES complex
    entries (a seeded sweep over the whole range of a double, plus the band
    around b_1, b_2 and b_3) each alone in a 1 x 1 stack, decided by the new
    check and by ``synthesis._over_bound`` with the same m."""
    rng = random.Random(20261024)
    entries = []
    for m in (1, 2, 3):
        b = own_bound(m)
        for _ in range(N_ENTRIES//6):
            r = b*(1.0+rng.uniform(-4.0, 4.0)*2.0**-53)
            t = rng.uniform(0.0, 2.0*math.pi)
            entries.append((m, complex(r*math.cos(t), r*math.sin(t))))
            entries.append((m, complex(r, 0.0)))
    for _ in range(N_ENTRIES//2):
        mag = 10.0**rng.uniform(-8.0, 308.0)
        t = rng.uniform(0.0, 2.0*math.pi)
        entries.append((1, complex(mag*math.cos(t), mag*math.sin(t))))
    for m, z in entries:
        s = np.zeros((1, m, m), dtype=complex)
        s[0, 0, 0] = z
        beta = sy._magnitude_bound(m)*sy._BOUND_SCALE
        over = bool(sy._over_bound(s, beta)[0])
        assert over == own_over_float(z, m), (m, z.real.hex(), z.imag.hex())
        assert (_first_refused_index(s) == 0) == over, (m, z.real.hex(), z.imag.hex())


# --------------------------------------------------------------------------
# G2.1: the two in-band rows that argue the two expected survivors
# --------------------------------------------------------------------------

# m = 2, diagonals b_2, the off-diagonal entry z (and its conjugate) within a
# few ulps of b_2, so the rule alone decides (inside its stated band
# b_2 (1 -+ 2^-51) exact arithmetic does not):
# (a) entries strictly BELOW b_2 in exact arithmetic, where accepting is the
# exact answer, and numpy's abs rounds them up across b_2 on this host (that
# last fact is host dependent and is not asserted, only the rule's decision);
_ABS_ROWS = (
    ('-0x1.419a685d2e9d2p+1020', '-0x1.8e641a5f30094p+1020'),
    ('-0x1.e8c69473b3148p+1020', '-0x1.30e8998581281p+1019'),
    ('-0x1.d6d27ed2a13bdp+1020', '0x1.92585dc3083d9p+1019'),
    ('0x1.380b0399fa97ap+1019', '0x1.e7a6136f9b670p+1020'),
)
# (b) entries the squared comparison x*x + y*y > beta*beta refuses while the
# rule accepts them: inside the band the transcription is the reference, so
# a check written without the square root is not the rule's decision.
_SQUARED_ROWS = (
    ('0x1.cf6ab97fcb030p+1020', '-0x1.b36119ad025c1p+1019'),
    ('0x1.f12b259580175p+1020', '-0x1.e95db005624d1p+1018'),
    ('-0x1.a0dd2d3c8b82bp+1019', '0x1.d3a76195ce7d7p+1020'),
    ('-0x1.6781b0c644ed1p+1018', '0x1.f80cbed4b7749p+1020'),
)


def _in_band_stack(re_h, im_h, m=2):
    """2 I_m in every bin; bin 5 holds b_m on the two diagonals and z at
    (0, 1) with its conjugate below it: Hermitian, positive semidefinite
    (eigenvalues b_m -+ |z|), every entry within the bound."""
    z = complex(float.fromhex(re_h), float.fromhex(im_h))
    s = np.tile(2.0*np.eye(m, dtype=complex), (16, 1, 1))
    s[5, 0, 0] = s[5, 1, 1] = own_bound(m)
    s[5, 0, 1], s[5, 1, 0] = z, np.conj(z)
    return s, z


@pytest.mark.parametrize('re_h,im_h,strictly_below', (
    tuple((re_h, im_h, True) for re_h, im_h in _ABS_ROWS)
    + tuple((re_h, im_h, False) for re_h, im_h in _SQUARED_ROWS)))
def test_g21_in_band_entries_are_accepted(re_h, im_h, strictly_below):
    """G2.1, the band's edge: an off-diagonal entry within a few ulps of b_2
    is accepted by the rule and by check_csd, which returns the caller's own
    object without writing into it. Where the entry is strictly below b_2 in
    exact arithmetic (the _ABS_ROWS entries) accepting is also the exact
    answer; the _SQUARED_ROWS entries lie inside the stated band, where exact
    arithmetic does not decide and the transcription is the reference."""
    s, z = _in_band_stack(re_h, im_h)
    assert own_over_float(z, 2) is False
    assert own_over_exact(z, 2) is not True
    if strictly_below:
        assert Fraction(z.real)**2+Fraction(z.imag)**2 < Fraction(own_bound(2))**2
    assert own_first_bad(s) is None
    before = s.tobytes()
    out = sp.check_csd(s)
    assert out is s
    assert s.tobytes() == before


def test_g21_the_squared_comparison_is_not_the_rule():
    """The argument for the mutant that drops the square root: on the
    _SQUARED_ROWS entries the rule accepts while ``x*x + y*y > beta*beta``
    refuses, so the two forms are not equivalent (the implementer's mutant
    list argued they were, on 8000 samples with 0 mismatches; this is a pure
    arithmetic statement, the same on every host). The entries sit inside the
    rule's stated band, where the card makes the transcription the
    reference."""
    for re_h, im_h in _SQUARED_ROWS:
        _, z = _in_band_stack(re_h, im_h)
        assert own_over_exact(z, 2) is None, (re_h, im_h)
        assert own_over_float(z, 2) is False, (re_h, im_h)
        assert _squared_over(z, 2) is True, (re_h, im_h)


# --------------------------------------------------------------------------
# G2.2: the random stacks
# --------------------------------------------------------------------------

def _random_stacks(n):
    """n accepted stacks from numpy.random.default_rng(20261025): F 1 to 64,
    m 1 to 8, per bin S = c A A^H with A complex normal and c so that
    max|S| = 0.5 b_m, and one complex normal kernel K per stack (scaled by
    the exact 2^-10, so the product stays finite and the byte comparison
    stays meaningful)."""
    rng = np.random.default_rng(20261025)
    out = []
    for _ in range(n):
        F = int(rng.integers(1, 65))
        m = int(rng.integers(1, 9))
        a = rng.standard_normal((F, m, m))+1j*rng.standard_normal((F, m, m))
        s0 = a@a.conj().transpose(0, 2, 1)
        c = 0.5*own_bound(m)/np.abs(s0).max()
        s = c*s0
        d = int(rng.integers(1, 5))
        k = (rng.standard_normal((F, d, m))+1j*rng.standard_normal((F, d, m)))*2.0**-10
        out.append((F, m, d, s, k))
    return out


def test_g22_random_stacks(base_spectra):
    """G2.2: on N_STACKS accepted stacks (the card's law; 100 by default,
    1000 with MSRNOISE_GUARDS2_FULL=1) every entry is within the bound by
    this module's transcription, check_csd accepts and returns the caller's
    own complex128 object in C and in Fortran order without writing into it,
    the base function accepts them too, and propagate_csd returns the base
    function's result byte for byte on the same S_q and K."""
    stacks = _random_stacks(N_STACKS)
    assert max(np.abs(s).max()/own_bound(m) for _, m, _, s, _ in stacks) <= 1.0
    assert len({F for F, _, _, _, _ in stacks}) > 20
    assert {m for _, m, _, _, _ in stacks} >= {1, 8}
    for i, (F, m, d, s, k) in enumerate(stacks):
        assert own_first_bad(s) is None, (i, F, m)
        for order in ('C', 'F'):
            a = np.ascontiguousarray(s) if order == 'C' else np.asfortranarray(s)
            assert a.dtype == np.complex128
            before = a.tobytes()
            out = sp.check_csd(a)
            assert out is a, (i, F, m, order)
            assert a.tobytes() == before, (i, F, m, order)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            base_result = base_spectra.propagate_csd(k, s)
        q_before = s.tobytes()
        tip_result = sp.propagate_csd(k, s)
        assert s.tobytes() == q_before, (i, F, m)
        assert tip_result.shape == base_result.shape, (i, F, m)
        assert tip_result.tobytes() == base_result.tobytes(), (i, F, m, d)
        assert np.all(np.isfinite(tip_result)), (i, F, m, d)


# --------------------------------------------------------------------------
# B12: the loader and the run_noise command line
# --------------------------------------------------------------------------

_B12_LEVEL = (
    '  level:\n'
    '    - [1.0e-7, 5.0e-8]\n'
    '    - [5.0e-8, 1.0e-7]\n')
_B12_LEVEL_NEW = (
    '  level:\n'
    '    - [1.0e-7, 1.3e+308]\n'
    '    - [1.3e+308, 1.0e-7]\n'
    '  level_imag:\n'
    '    - [0.0, 1.3e+308]\n'
    '    - [-1.3e+308, 0.0]\n')


def _b12_yaml(tmp_path):
    """The card's row B12: the tracked noise case copied into tmp_path, its
    ``base_case`` made absolute and its level matrix replaced by the card's
    (every entry of modulus 1.84e308, not PSD)."""
    text = (ROOT/'configs/noise/flowing_slab_2g_groups.yaml').read_text(encoding='utf-8')
    assert text.count('base_case: ../cases/t1_flowing_slab_2g.yaml') == 1
    assert text.count(_B12_LEVEL) == 1
    text = text.replace('base_case: ../cases/t1_flowing_slab_2g.yaml',
                        'base_case: '+str(ROOT/'configs/cases/t1_flowing_slab_2g.yaml'))
    text = text.replace(_B12_LEVEL, _B12_LEVEL_NEW)
    assert text.count('1.3e+308') == 4
    path = tmp_path/'b12_flowing_slab_2g_groups.yaml'
    path.write_text(text, encoding='utf-8')
    return path


def test_b12_the_loader_names_the_bound(tmp_path):
    """B12, tip half (a loader row, not a workflow change): load_noise_sim
    refuses the card's level matrix with a ConfigError naming the bound, the
    index, b_m and m. Needs no base fixture, so a shallow checkout keeps the
    refusal; the companion test below shows the base loader accepts the same
    file."""
    path = _b12_yaml(tmp_path)
    want = 'source_csd: '+own_message('source_csd level matrix', 0, 2)
    with pytest.raises(config.ConfigError) as excinfo:
        config.load_noise_sim(str(path))
    assert str(excinfo.value) == want


def test_b12_the_base_loader_accepts_the_same_file(tmp_path, base_spectra,
                                                   monkeypatch):
    """B12, base half: with the base's check_csd patched in for the
    duration, the loader accepts the same file — the refusal above is the
    new bound's, not the loader's (this half alone skips without the base
    commit in the history)."""
    path = _b12_yaml(tmp_path)
    monkeypatch.setattr(sp, 'check_csd', base_spectra.check_csd)
    with warnings.catch_warnings():
        # the base's vacuous acceptance: abs overflows, the tolerance is inf
        warnings.simplefilter('ignore')
        cfg = config.load_noise_sim(str(path))
    assert isinstance(cfg, dict)


def test_b12_run_noise_exits_2(tmp_path):
    """B12: ``python -m msrnoise.workflows.run_noise`` on that YAML exits 2
    and prints the message on stderr (no manifest is written)."""
    path = _b12_yaml(tmp_path)
    out = tmp_path/'out'
    env = _clean_env()
    env['PYTHONPATH'] = str(ROOT/'src')
    p = subprocess.run([sys.executable, '-m', 'msrnoise.workflows.run_noise',
                        str(path), '--output-dir', str(out)],
                       capture_output=True, text=True, timeout=900,
                       cwd=str(ROOT), env=env)
    assert p.returncode == 2, (p.returncode, p.stdout[-800:], p.stderr[-800:])
    want = 'noise case failed: source_csd: '+own_message('source_csd level matrix', 0, 2)
    assert want in p.stderr, p.stderr[-800:]
    assert not (out/'manifest.json').exists()
