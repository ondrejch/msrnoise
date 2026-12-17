"""P1 (B150) of card TASK-20261024-04: the zero sum of the Poisson void train.

Rule R1, as the card states it: in ``synthesis.poisson_void_train``, right
after ``Xb = fs*H*A[:, None]`` and inside the same ``np.errstate`` block, one
statement sets ``+0+0j`` in every entry ``Xb[j, d]`` whose amplitude sum
``A[j] = sum_n a_n exp(-i omega_j t_n)`` is exactly zero and whose product is
not finite (``(a + i b)(0 + 0i)`` is NaN there when a part of ``fs H`` is
infinite). The product line, the draws, ``A``'s accumulation, ``_records``,
``_campbell_factor``, the expected CSD, the final check, the returned keys and
every other bit stay the same.

Rows (the card's preregistered table), called as
``poisson_void_train(H_band, rate, amplitudes, fs, N, band_hz, seed)`` with
``f = numpy.fft.rfftfreq(N, d=1/fs)``, ``band_hz = (f[1], f[N//2 - 1])`` and
``H_band = numpy.tile(numpy.asarray(h, dtype=complex), (|B|, 1))``:

* V1-V4, V7: refused at the base (fields ``x, X``) and accepted by R1; the band
  values are the exact ``+0`` (MV9's mutant writes ``-0``) and, in V1, X and x
  are byte-equal to ``numpy.zeros`` while ``expected_csd[:, 0, 0]`` is
  ``2 rate m2 h^2`` of the input doubles within 1e-15 relative (exact rational
  arithmetic here; the value is 2e300, formed in the scaled arithmetic of
  ``_campbell_factor``).
* V2 and V3: count 641 with zero amplitudes, so ``A`` is exactly zero without
  a count test; V3's law is ``('uniform', 0.0, 0.0)``.
* V4: two channels, so the rule can be seen entry by entry: the infinite
  channel is restored, the finite one keeps its signed zero (real part ``-0``,
  imaginary part ``+0``, the bits of ``(fs*h)*(0+0j)``).
* V5: an accepted count-0 train; nothing may change, signed zeros included.
* V6: count 4 with ``fs |H|`` above the largest double; the sum is not zero
  there, so R1 cannot restore it (OQ-2 keeps this a documented limit) and the
  refusal, fields and message are the base's.
* V8: the band sum is zero (restored) but the expected CSD overflows; the tip
  refuses naming ``expected_csd`` alone.
* T: the three refusals of ``tests/test_synthesis.py::
  test_final_check_poisson_void_train`` (not edited here), same messages.
* Z1 (this module's own row, added in review of ``7418f4c``): one arrival of
  subnormal amplitude 5e-324 whose single band sum has exactly one zero part
  (``A.real == 0`` yet ``A != 0``). The rule keys on complex equality, so
  nothing is restored and the row stays refused with the base's fields — the
  input that separates the rule's key from a key on ``A.real == 0``.

Each preregistered row is tested twice: the tip half (the card's tip column,
this module's transcription, and the tip's returned draws) needs nothing but
the working tree and therefore runs in every checkout, including a shallow CI
clone; the base half (the card's base column, and the base/tip message
equality on the ``tip='same'`` rows) reads the base file through git and skips
when ``4786be5`` is not in the history, as do the two genuine base
comparisons (the V5 bitwise row and grid G1).

Grid G1: 200 trains from ``numpy.random.default_rng(20261024)`` with the card's
fs/D/N/band/H/rate/amplitude/seed laws (the first 20 by default,
``MSRNOISE_GUARDS2_FULL=1`` for all 200); every returned array, ``count`` and
``m2`` are byte-equal between the base function and the tip, per OpenBLAS
kernel (records reproduce bitwise only on the same kernel, AGENTS.md
"Synthesis scaling").

References derived here, not read from the implementation or from the
planner's or implementer's probes:

* the base function is the one function of ``git show
  <BASE>:src/msrnoise/synthesis.py``, extracted with ``ast.get_source_segment``
  from that source text written into ``tmp_path`` and exec'd in the tip
  module's globals (the base file itself is never imported from the tree);
* the draws (count, then times, then amplitudes) from the seed record's own
  ``SeedSequence`` -> ``PCG64``; the sum ``A`` summed void by void from its
  definition; the band product as ``(fs*H)*A`` in the stated order; ``X`` zero
  outside the band and ``x = irfft(X, n=N)``;
* the expected CSD's representability from exact rational arithmetic:
  ``2 rate m2 |H_d|^2`` with ``m2 = a^2`` or ``(lo^2 + lo hi + hi^2)/3`` as a
  ``Fraction`` of the input doubles, so the decision is the mathematical one
  and not the order of the implementation's multiplications (which overflow in
  ``H H^H`` where ``_campbell_factor``'s scaled form does not);
* the non-finite field order ``x, X, H, expected_csd`` is parsed out of the
  refusal message itself and compared with the card's column, so the order
  asserted is the implementation's.

Not asserted here: the count >= 1 overflow itself (V6 stays refused by
default, OQ-2), and any bit across two different BLAS kernels.
"""
from __future__ import annotations

import ast
import math
import os
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from msrnoise import synthesis as sy

BASE = '4786be588f922abd90b0d7b87e5cc55a07d8ea84'   # base of d197ff3 (P1)
ROOT = Path(__file__).resolve().parents[1]
FULL = os.environ.get('MSRNOISE_GUARDS2_FULL') == '1'
N_TRAINS = 200
DEFAULT_TRAINS = 20
DBL_MAX = float(np.finfo(float).max)


# --------------------------------------------------------------------------
# the base function (git show into tmp_path, one function exec'd)
# --------------------------------------------------------------------------

def _clean_env():
    """os.environ without any GIT_* key (TASK-20261007-03)."""
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@pytest.fixture(scope='module')
def base_train(tmp_path_factory):
    """``poisson_void_train`` of the base commit, from ``git show`` written
    into ``tmp_path`` and exec'd (skipped without git history, as the other
    base-copy fixtures of the suite)."""
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'show',
                            f'{BASE}:src/msrnoise/synthesis.py'],
                           capture_output=True, text=True, timeout=120,
                           env=_clean_env())
    except (OSError, subprocess.SubprocessError):
        pytest.skip('git unavailable')
    if p.returncode != 0:
        pytest.skip(f'base commit {BASE} not in this history: {p.stderr.strip()[:200]}')
    path = tmp_path_factory.mktemp('p1_base') / 'synthesis_base.py'
    path.write_text(p.stdout, encoding='utf-8')
    src = path.read_text(encoding='utf-8')
    fn = [n for n in ast.parse(src).body
          if isinstance(n, ast.FunctionDef) and n.name == 'poisson_void_train']
    assert len(fn) == 1, 'the base file must hold exactly one poisson_void_train'
    ns = dict(vars(sy))
    exec(compile(ast.get_source_segment(src, fn[0]), '<base poisson_void_train>',
                 'exec'), ns)
    assert 'Xb[' not in ast.get_source_segment(src, fn[0]), \
        'the base function must not hold the R1 statement'
    return ns['poisson_void_train']


# --------------------------------------------------------------------------
# my own transcription
# --------------------------------------------------------------------------

def _grid(fs, N):
    return np.fft.rfftfreq(N, d=1.0 / fs)


def _band(fs, N):
    """The card's band: (f[1], f[N//2 - 1]), every bin 1..N/2 - 1."""
    f = _grid(fs, N)
    return (float(f[1]), float(f[N // 2 - 1]))


def _band_bins(fs, N, band):
    f = _grid(fs, N)
    return np.flatnonzero((f >= band[0]) & (f <= band[1]))


def _draws(seed, rate, fs, N, amplitudes):
    """The documented draw order: the count, the times, the amplitudes."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(int(seed))))
    T = N / fs
    count = int(rng.poisson(rate * T))
    t = rng.uniform(0.0, T, count)
    if isinstance(amplitudes, tuple):
        a = rng.uniform(float(amplitudes[1]), float(amplitudes[2]), count)
    else:
        a = np.full(count, float(amplitudes))
    return count, t, a


def _m2_exact(amplitudes):
    """E[a^2] as a Fraction of the input doubles: a^2, or
    (lo^2 + lo hi + hi^2)/3 for the uniform law."""
    if isinstance(amplitudes, tuple):
        lo, hi = Fraction(float(amplitudes[1])), Fraction(float(amplitudes[2]))
        return (lo * lo + lo * hi + hi * hi) / 3
    a = Fraction(float(amplitudes))
    return a * a


def _sum_amplitudes(fs, N, bins, t, a):
    """A_j = sum_n a_n exp(-i omega_j t_n), void by void, from the definition
    (used at the rate of the draws, never as the implementation's product)."""
    om = 2.0 * math.pi * _grid(fs, N)[bins]
    A = np.zeros(bins.size, dtype=complex)
    for tn, an in zip(t, a):
        A += an * np.exp(-1j * om * tn)
    return A


def _product(fs, H, A):
    """(fs*H)*A in the order the base function evaluates it."""
    with np.errstate(over='ignore', invalid='ignore'):
        return (fs * H) * A[:, None]


def _records(Xb, bins, N):
    """X (D, N/2 + 1) zero outside the band, and x = irfft(X, n=N)."""
    X = np.zeros((Xb.shape[1], N // 2 + 1), dtype=complex)
    X[:, bins] = Xb.T
    with np.errstate(over='ignore', invalid='ignore'):
        return X, np.fft.irfft(X, n=N, axis=-1)


def _expected_csd_finite(rate, amplitudes, H):
    """Per entry: is 2 rate m2 |H_d|^2 representable as a double? Exact
    rational arithmetic on the input doubles (so the answer is the
    mathematical one, independent of the order of the multiplications)."""
    m2 = _m2_exact(amplitudes)
    nu = Fraction(float(rate))
    out = np.zeros(H.shape, dtype=bool)
    for j in range(H.shape[0]):
        for d in range(H.shape[1]):
            re, im = Fraction(float(H[j, d].real)), Fraction(float(H[j, d].imag))
            v = 2 * nu * m2 * (re * re + im * im)
            try:
                out[j, d] = math.isfinite(float(v))
            except OverflowError:      # above DBL_MAX: not representable
                out[j, d] = False
    return out


def _own_fields(row, H, bins):
    """The non-finite returned fields predicted here, in the order the final
    check names them (x, X, H, expected_csd)."""
    count, t, a = _draws(row['seed'], row['rate'], row['fs'], row['N'],
                         row['amplitudes'])
    A = _sum_amplitudes(row['fs'], row['N'], bins, t, a) if count else \
        np.zeros(bins.size, dtype=complex)
    X, x = _records(_product(row['fs'], H, A), bins, row['N'])
    bad = []
    if not np.all(np.isfinite(x)):
        bad.append('x')
    if not np.all(np.isfinite(X)):
        bad.append('X')
    if not np.all(np.isfinite(H)):
        bad.append('H')
    if not np.all(_expected_csd_finite(row['rate'], row['amplitudes'], H)):
        bad.append('expected_csd')
    return bad, count, A, X, x


def _bits(obj):
    """dtype, shape and bytes of an array; a recursive form for a result."""
    if isinstance(obj, np.ndarray):
        return ('array', obj.dtype.str, obj.shape, obj.tobytes())
    if isinstance(obj, dict):
        return ('dict', tuple((k, _bits(obj[k])) for k in sorted(obj)))
    if isinstance(obj, (list, tuple)):
        return (type(obj).__name__, tuple(_bits(v) for v in obj))
    return (type(obj).__name__, repr(obj))


def _call(fn, row):
    """('accepted', result) or ('refused', message) of one row."""
    try:
        return 'accepted', fn(*(row['args']))
    except ValueError as exc:
        return 'refused', str(exc)


def _fields_of(message):
    """The field list out of the final check's message, in its order."""
    head = 'the returned '
    assert head in message, message
    rest = message.split(head, 1)[1]
    return rest.split(' must be finite', 1)[0].split(', ')


# --------------------------------------------------------------------------
# the card's rows (V1-V8)
# --------------------------------------------------------------------------

_ROWS = {
    # id: N, fs, h (per channel), rate, amplitudes, seed, count, base, tip
    # base/tip: None accepted, 'same' refused with the base's message,
    # a list of fields refused naming them in this order.
    'V1': dict(N=64, fs=1e10, h=[1e300], rate=1e-300, amplitudes=1.0, seed=1,
               count=0, base=['x', 'X'], tip=[]),
    'V2': dict(N=64, fs=1e10, h=[1e300], rate=1e11, amplitudes=0.0, seed=1,
               count=641, base=['x', 'X'], tip=[]),
    'V3': dict(N=64, fs=1e10, h=[1e300], rate=1e11,
               amplitudes=('uniform', 0.0, 0.0), seed=1,
               count=641, base=['x', 'X'], tip=[]),
    'V4': dict(N=64, fs=1e10, h=[1e300, -1 + 1j], rate=1e-300, amplitudes=1.0,
               seed=1, count=0, base=['x', 'X'], tip=[]),
    'V5': dict(N=64, fs=100.0, h=[1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j],
               rate=1e-30, amplitudes=1.0, seed=1,
               count=0, base=[], tip=[]),
    'V6': dict(N=1024, fs=1e10, h=[1e300], rate=5e7, amplitudes=1e-155, seed=3,
               count=4, base=['x', 'X'], tip='same'),
    'V7': dict(N=64, fs=2.0, h=[0.75 * DBL_MAX], rate=5e-324, amplitudes=1.0,
               seed=1, count=0, base=['x', 'X'], tip=[]),
    'V8': dict(N=64, fs=1e10, h=[1e300], rate=1e-200, amplitudes=1.0, seed=1,
               count=0, base=['x', 'X', 'expected_csd'], tip=['expected_csd']),
    # Z1, this module's own row (REV-7418f4c-02): N = 4 makes the card's band
    # the single bin f[1]; one arrival (seed 10) of amplitude 5e-324 gives the
    # sum A = +0+5e-324j — exactly one zero part — with fs*H = 1e310 infinite.
    # The rule (complex equality) restores nothing, so base and tip refuse
    # word for word; a rule keyed on A.real == 0 would accept with X = 0.
    'Z1': dict(N=4, fs=1e10, h=[1e300], rate=2.5e9, amplitudes=5e-324, seed=10,
               count=1, base=['x', 'X'], tip='same'),
}
ROW_IDS = list(_ROWS)


def _row(row_id):
    """The row's call arguments and the H_band the card's grid defines."""
    r = _ROWS[row_id]
    N, fs = r['N'], r['fs']
    band = _band(fs, N)
    H = np.tile(np.asarray(r['h'], dtype=complex), (N // 2 - 1, 1))
    args = (H, r['rate'], r['amplitudes'], fs, N, band, r['seed'])
    return dict(r, id=row_id, H=H, band=band, bins=_band_bins(fs, N, band),
                args=args)


def _expected_tip(row):
    return [] if row['tip'] is None else \
        (row['base'] if row['tip'] == 'same' else row['tip'])


@pytest.mark.parametrize('row_id', ROW_IDS)
def test_row_tip_decision_and_field_list(row_id):
    """G2.1, the tip half (runs without the base commit): the decision and the
    non-finite field list (in the order the message names them) of the card's
    row at the tip, against the card's tip column and against this module's
    own transcription (whose count, draws and base-column field prediction
    are checked too); the tip's returned draws are the ones derived here."""
    row = _row(row_id)
    own, count, _, _, _ = _own_fields(row, row['H'], row['bins'])
    assert count == row['count'], (row_id, count, row['count'])
    assert own == row['base'], (row_id, own, row['base'])

    kind_t, out_t = _call(sy.poisson_void_train, row)
    want = _expected_tip(row)
    assert kind_t == ('accepted' if not want else 'refused'), (row_id, kind_t, out_t)
    if kind_t == 'accepted':
        assert out_t['count'] == count
        _, t, a = _draws(row['seed'], row['rate'], row['fs'], row['N'],
                         row['amplitudes'])
        assert np.array_equal(out_t['times_s'], t)
        assert np.array_equal(out_t['amplitudes'], a)
    else:
        assert _fields_of(out_t) == want, (row_id, out_t)


@pytest.mark.parametrize('row_id', ROW_IDS)
def test_row_base_decision_and_field_list(row_id, base_train):
    """G2.1, the base half (skipped without the base commit in the history):
    the base's decision and non-finite field list as the card states them; on
    the ``tip='same'`` rows (V6, Z1) the tip's refusal is word for word the
    base's."""
    row = _row(row_id)
    kind_b, out_b = _call(base_train, row)
    assert kind_b == ('accepted' if not row['base'] else 'refused'), (row_id, kind_b)
    if kind_b == 'refused':
        assert _fields_of(out_b) == row['base'], (row_id, out_b)
        assert out_b.startswith('poisson_void_train: the returned '), out_b
        assert 'must be finite' in out_b

    if row['tip'] == 'same':
        kind_t, out_t = _call(sy.poisson_void_train, row)
        assert kind_t == 'refused', (row_id, out_t)
        assert _fields_of(out_t) == row['base'], (row_id, out_t)
        assert out_t == out_b, (row_id, out_b, out_t)


def test_v1_a_zero_sum_bin_returns_the_exact_zero():
    """V1: count 0, so every band sum is exactly zero; with fs H = 1e310 the
    base is refused and R1 restores it: X and x are byte-equal to
    numpy.zeros of their shapes and expected_csd[:, 0, 0] is 2 rate m2 h^2
    (2e300) within 1e-15 relative. m2 = a^2 = 1."""
    row = _row('V1')
    kind, res = _call(sy.poisson_void_train, row)
    assert kind == 'accepted', res
    assert res['count'] == 0 and res['m2'] == 1.0
    assert res['X'].tobytes() == np.zeros_like(res['X']).tobytes()
    assert res['x'].tobytes() == np.zeros_like(res['x']).tobytes()
    assert res['X'].shape == (1, 64 // 2 + 1) and res['x'].shape == (1, 64)
    exact = float(Fraction(2) * Fraction(row['rate']) * Fraction(1.0)
                  * Fraction(row['h'][0]) ** 2)
    assert abs(exact - 2e300) <= 1e-15 * 2e300       # the input doubles' value
    got = res['expected_csd'][:, 0, 0]
    assert np.all(np.isfinite(got))
    assert np.all(got == got[0])
    assert abs(got[0].real - exact) <= 1e-15 * abs(exact), (got[0], exact)
    assert got[0].imag == 0.0


def test_v2_v3_zero_amplitudes_at_count_641():
    """V2, V3: 641 arrivals of amplitude zero (constant 0, and the uniform law
    0..0) leave A = +0+0j without a count test, so R1 restores X and x to all
    +0 bytes; m2 = 0 and the expected CSD is exactly zero."""
    for row_id in ('V2', 'V3'):
        row = _row(row_id)
        kind, res = _call(sy.poisson_void_train, row)
        assert kind == 'accepted', (row_id, res)
        assert res['count'] == 641 and res['m2'] == 0.0
        assert res['X'].tobytes() == np.zeros_like(res['X']).tobytes(), row_id
        assert res['x'].tobytes() == np.zeros_like(res['x']).tobytes(), row_id
        assert np.all(res['expected_csd'] == 0)


def test_v4_the_infinite_channel_only_is_restored():
    """V4: two channels at count 0; fs*h = 1e310 for channel 0 (NaN at a zero
    sum, restored to +0) and fs*(-1+1j) = -1e10+1e10j for channel 1, finite,
    whose product with the exact zero is the signed zero of (fs*h)*(0+0j):
    real part -0, imaginary part +0, at every band bin, untouched by R1."""
    row = _row('V4')
    kind, res = _call(sy.poisson_void_train, row)
    assert kind == 'accepted', res
    bins = row['bins']
    assert len(bins) == 64 // 2 - 1
    ch0 = res['X'][0]
    assert ch0.tobytes() == np.zeros_like(ch0).tobytes()
    assert np.all(res['x'][0] == 0)
    ch1 = res['X'][1][bins]
    mine = (row['fs'] * row['H'][:, 1]) * (0 + 0j)
    assert ch1.tobytes() == mine.tobytes()
    assert np.all(ch1.real == 0.0) and np.all(np.signbit(ch1.real))
    assert np.all(ch1.imag == 0.0) and not np.any(np.signbit(ch1.imag))
    off = np.setdiff1d(np.arange(res['X'].shape[1]), bins)
    assert np.all(res['X'][:, off] == 0)


def test_v5_an_accepted_count_zero_train_is_bitwise_the_base(base_train):
    """V5: count 0 at fs = 100 Hz, four channels whose products are finite and
    carry signed zeros (channel 1 real part -0, channel 2 imaginary part -0 at
    every band bin); every returned array and the record's count and m2 are
    byte-equal to the base function's: R1 replaces only non-finite entries."""
    row = _row('V5')
    a = base_train(*row['args'])
    b = sy.poisson_void_train(*row['args'])
    for key in ('x', 'X', 'H', 'expected_csd', 'times_s', 'amplitudes'):
        assert _bits(a[key]) == _bits(b[key]), key
    assert a['count'] == b['count'] == 0 and a['m2'] == b['m2'] == 1.0
    bins = row['bins']
    assert np.all(np.signbit(b['X'][1][bins].real)) and \
        np.all(b['X'][1][bins].real == 0.0)
    assert np.all(np.signbit(b['X'][2][bins].imag)) and \
        np.all(b['X'][2][bins].imag == 0.0)
    assert _bits(a) == _bits(b)


def test_v7_the_largest_scale_at_a_subnormal_rate():
    """V7: fs = 2 Hz and h = 0.75 DBL_MAX, so fs*h overflows; rate 5e-324 (the
    smallest subnormal) gives count 0 and A = 0, and R1 restores X and x to
    all +0 bytes."""
    row = _row('V7')
    kind, res = _call(sy.poisson_void_train, row)
    assert kind == 'accepted', res
    assert res['count'] == 0 and res['m2'] == 1.0
    assert res['X'].tobytes() == np.zeros_like(res['X']).tobytes()
    assert res['x'].tobytes() == np.zeros_like(res['x']).tobytes()
    assert np.all(np.isfinite(res['expected_csd']))


def test_t_the_three_existing_refusals_are_unchanged(base_train):
    """T: the three refusals of tests/test_synthesis.py::
    test_final_check_poisson_void_train keep their fields and their messages
    word for word (the tip's message equals the base's): expected_csd alone at
    fs = 1 kHz and H = 1e160; x alone at fs = 1e303; x, X and expected_csd at
    fs = 1e306."""
    cases = (
        (1000.0, 1000, (10.0, 25.0), 1e160, 5.0, ['expected_csd']),
        (1e303, 1000, (1e300, 4.98e302), 1e3, 3e300, ['x']),
        (1e306, 1000, (1e303, 4.98e305), 1e3, 3e303, ['x', 'X', 'expected_csd']),
    )
    for fs, N, band, Hv, rate, fields in cases:
        bins = _band_bins(fs, N, band)
        H = np.full((bins.size, 1), Hv + 0j)
        row = dict(id='T', N=N, fs=fs, h=[Hv], rate=rate, amplitudes=1.0,
                   seed=1, H=H, band=band, bins=bins,
                   args=(H, rate, 1.0, fs, N, band, 1))
        own, count, _, _, _ = _own_fields(row, H, bins)
        assert count >= 1
        assert own == fields, (fs, own, fields)
        kind_b, msg_b = _call(base_train, row)
        kind_t, msg_t = _call(sy.poisson_void_train, row)
        assert kind_b == kind_t == 'refused', (fs, kind_b, kind_t)
        assert msg_t == msg_b, (fs, msg_b, msg_t)
        assert _fields_of(msg_t) == fields, (fs, msg_t)


# --------------------------------------------------------------------------
# bitwise grid G1
# --------------------------------------------------------------------------

def _train(i, rng):
    """Train i of grid G1, drawn in the card's order: the fs form, D, the H
    normal sample and its one magnitude factor, and the rate class."""
    form = int(rng.integers(0, 6))
    if form == 0:
        fs = 37.3
    elif form == 1:
        fs = 100.0
    elif form == 2:
        fs = 128.0
    elif form == 3:
        fs = 1000.0
    elif form == 4:
        fs = 1.0 + 1e4 * float(rng.uniform(0.0, 1.0))
    else:
        fs = 1e-6 + 1e-3 * float(rng.uniform(0.0, 1.0))
    D = int(rng.integers(1, 4))
    N = 256
    f = _grid(fs, N)
    band = (float(f[3]), float(f[N // 2 - 5]))
    nb = int(np.count_nonzero((f >= band[0]) & (f <= band[1])))
    scale = 10.0 ** float(rng.uniform(-30.0, 30.0))
    H = (rng.standard_normal((nb, D))
         + 1j * rng.standard_normal((nb, D))) * scale
    rate = float(rng.choice(np.array([1e-6, 0.5, 10.0, 300.0]))) * (fs / N) * 8.0
    amplitudes = 1.0 if i % 2 == 0 else ('uniform', 0.5, 1.5)
    return dict(id=f'G1[{i}]', i=i, N=N, fs=fs, h=None, H=H, band=band,
                rate=rate, amplitudes=amplitudes, seed=i,
                bins=_band_bins(fs, N, band),
                args=(H, rate, amplitudes, fs, N, band, i))


@pytest.fixture(scope='module')
def grid_trains():
    rng = np.random.default_rng(20261024)
    return [_train(i, rng) for i in range(N_TRAINS)]


@pytest.mark.parametrize('i', range(DEFAULT_TRAINS if not FULL else N_TRAINS))
def test_grid_g1_is_bitwise_the_base(i, grid_trains, base_train):
    """G1.2: on grid G1 every returned array (x, X, H, expected_csd, times_s,
    amplitudes), count, m2 and the whole record are byte-equal between the
    base function and the tip, on this OpenBLAS kernel. The card's grid is 200
    trains; the default runs the first 20 (MSRNOISE_GUARDS2_FULL=1 for all)."""
    row = grid_trains[i]
    a = base_train(*row['args'])
    b = sy.poisson_void_train(*row['args'])
    assert a['count'] == b['count']
    assert _bits(a['m2']) == _bits(b['m2'])
    for key in ('x', 'X', 'H', 'expected_csd', 'times_s', 'amplitudes',
                'f_hz', 'omega_rad_s', 'bins', 'flags'):
        assert _bits(a[key]) == _bits(b[key]), (i, key)
    assert _bits(a) == _bits(b), i
    assert np.all(np.isfinite(b['X']))
    assert np.all(_expected_csd_finite(row['rate'], row['amplitudes'], row['H']))


def test_grid_g1_holds_zero_sum_and_nonzero_sum_trains(grid_trains, base_train):
    """The grid is not vacuous on either side of the rule: some of the trains
    run have count 0 (every band sum exactly zero and every product finite, so
    R1 replaces nothing and the base's signed zeros survive), and some have a
    nonzero sum with signed zeros of their own; both are bitwise the base."""
    run = grid_trains[:DEFAULT_TRAINS if not FULL else N_TRAINS]
    zeros = [r for r in run
             if _draws(r['seed'], r['rate'], r['fs'], r['N'], r['amplitudes'])[0] == 0]
    nz = [r for r in run
          if _draws(r['seed'], r['rate'], r['fs'], r['N'], r['amplitudes'])[0] > 0]
    assert zeros and nz
    sign_seen = False
    for row in zeros[:3]:
        a, b = base_train(*row['args']), sy.poisson_void_train(*row['args'])
        assert a['count'] == 0
        assert _bits(a['X']) == _bits(b['X'])
        sign_seen = sign_seen or bool(np.any(np.signbit(a['X'].real)
                                             | np.signbit(a['X'].imag)))
    assert sign_seen, 'a finite signed zero must survive the rule unchanged'


# --------------------------------------------------------------------------
# white box: only zero-sum entries are ever replaced
# --------------------------------------------------------------------------

def _strict_zero_sum(count, a):
    """A structurally zero sum: no arrivals, or every amplitude zero (then
    every product exp(..)*a_n is +0 and their sum is +0, whatever BLAS does)."""
    return count == 0 or not np.any(a)


def test_replacement_happens_only_at_non_finite_zero_sum_entries(grid_trains):
    """G1.1: the rule entry by entry, against this module's own A and
    ``(fs*H)*A``. Where the sum is structurally zero, the tip's band values
    are my product with exactly the non-finite entries set to +0 (nothing else
    moves, finite signed zeros included); where the sum is not zero, a
    non-finite product is never restored. Non-vacuous: V1-V4 and V7 each
    restore every band entry, V4's channel 1 and the count-0 grid trains keep
    finite signed zeros unchanged, V6 has 511 non-finite entries at a
    nonzero sum that stay non-finite, and Z1 has a nonzero sum whose REAL
    part alone is zero — the rule's key (complex equality) leaves its
    non-finite entry untouched, a key on ``A.real == 0`` would not."""
    restored = kept = 0
    rows = [_row(k) for k in ('V1', 'V2', 'V3', 'V4', 'V5', 'V7')]
    run = grid_trains[:DEFAULT_TRAINS if not FULL else N_TRAINS]
    zero_trains = [r for r in run
                   if _draws(r['seed'], r['rate'], r['fs'], r['N'],
                             r['amplitudes'])[0] == 0][:3]
    for row in rows + zero_trains:
        count, t, a = _draws(row['seed'], row['rate'], row['fs'], row['N'],
                             row['amplitudes'])
        if not _strict_zero_sum(count, a):
            continue
        A = np.zeros(row['bins'].size, dtype=complex)
        P = _product(row['fs'], row['H'], A)
        kind, res = _call(sy.poisson_void_train, row)
        assert kind == 'accepted', (row['id'], res)
        got = res['X'][:, row['bins']].T
        replace = (A == 0)[:, None] & ~np.isfinite(P)
        want = np.where(replace, 0 + 0j, P)
        assert got.tobytes() == want.tobytes(), row['id']
        keep = (A == 0)[:, None] & np.isfinite(P)
        assert got[keep].tobytes() == P[keep].tobytes(), row['id']
        restored += int(np.count_nonzero(replace))
        kept += int(np.count_nonzero(keep))
    # a nonzero sum never has its overflow restored: V6
    v6 = _row('V6')
    count, t, a = _draws(v6['seed'], v6['rate'], v6['fs'], v6['N'],
                         v6['amplitudes'])
    assert count > 0 and np.all(a > 0)
    A = _sum_amplitudes(v6['fs'], v6['N'], v6['bins'], t, a)
    assert not np.any(A == 0)
    P = _product(v6['fs'], v6['H'], A)
    nonfinite_nonzero = int(np.count_nonzero(~np.isfinite(P)))
    kind, res = _call(sy.poisson_void_train, v6)
    assert kind == 'refused'
    assert nonfinite_nonzero == v6['bins'].size == 511
    # and the two keys differ exactly where Z1 sits: a nonzero sum whose
    # real part alone is zero (A != 0, A.real == 0). The rule's key (A == 0)
    # restores nothing and the tip refuses; a key on A.real == 0 would
    # replace the non-finite product with +0 and accept.
    z1 = _row('Z1')
    count, t, a = _draws(z1['seed'], z1['rate'], z1['fs'], z1['N'],
                         z1['amplitudes'])
    assert count == 1 and a[0] == 5e-324
    A = _sum_amplitudes(z1['fs'], z1['N'], z1['bins'], t, a)
    assert not np.any(A == 0) and np.any(A.real == 0)
    P = _product(z1['fs'], z1['H'], A)
    assert int(np.count_nonzero(~np.isfinite(P))) == z1['bins'].size == 1
    kind, res = _call(sy.poisson_void_train, z1)
    assert kind == 'refused'
    assert restored > 0 and kept > 0


def test_z1_a_zero_real_part_is_not_a_zero_sum():
    """Z1 (REV-7418f4c-02): one arrival of amplitude 5e-324 at the single bin
    f[1] of an N = 4 grid gives the implementation's sum A = +0+5e-324j — the
    real part underflows to exactly zero, the sum is not zero. With
    fs*H = 1e310 the product is NaN+infj and R1, keyed on complex equality,
    restores nothing: the tip refuses naming x and X. Both A forms (my
    void-by-void sum and the function's exp-times-amplitudes form of the same
    documented draws) are checked, so the row is on the rule's own input:
    a variant keyed on ``A.real == 0`` would zero the entry and accept."""
    row = _row('Z1')
    count, t, a = _draws(row['seed'], row['rate'], row['fs'], row['N'],
                         row['amplitudes'])
    assert count == 1 and a[0] == 5e-324
    A_mine = _sum_amplitudes(row['fs'], row['N'], row['bins'], t, a)
    om = 2.0 * math.pi * _grid(row['fs'], row['N'])[row['bins']]
    A_impl = np.exp(-1j * np.outer(om, t)) @ a      # the function's own form
    assert A_mine.tobytes() == A_impl.tobytes(), (A_mine, A_impl)
    A = A_mine[0]
    assert A.real == 0.0 and A.imag != 0.0 and abs(A.imag) == 5e-324
    with np.errstate(over='ignore', invalid='ignore'):
        P = (row['fs'] * row['H']) * A_mine
    assert int(np.count_nonzero(~np.isfinite(P))) == 1
    kind, res = _call(sy.poisson_void_train, row)
    assert kind == 'refused', res
    assert _fields_of(res) == ['x', 'X'], res
