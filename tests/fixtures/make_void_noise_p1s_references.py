"""Write tests/fixtures/void_noise_p1s_references.json: the 50-digit mpmath
references of the sphere form factor F(z) = 3 (sin z - z cos z)/z^3 (F(0) =
1) used by tests/test_void_noise_p1s.py (card TASK-20261025-07, P1s, B2).

Each z is the double that the test passes to synthetic_form_factor, taken
exactly (mpmath.mpf(float)); F is evaluated from the closed form at 200
working digits (the cancellation of sin z - z cos z at z = 1e-12 costs
about 24 digits) and stored to 50 significant digits. Independent of the
code under test: no msrnoise import.

Run from the repository root:

    .venv/bin/python tests/fixtures/make_void_noise_p1s_references.py
"""
from __future__ import annotations

import json
from pathlib import Path

import mpmath

OUT = Path(__file__).resolve().parent / 'void_noise_p1s_references.json'

# B2's eleven z values (card), then the test author's own: both sides of the
# series threshold of any implementation (0.3 to 1.5), negative z (F is
# even), the zeros and extremes of F up to 100.
Z_B2 = (0.0, 1e-12, 1e-8, 1e-4, 1e-2, 0.1, 0.5, 1.0, 4.4934094579, 10.0, 100.0)
Z_EXTRA = (0.3, 0.7, 0.9, 0.99, 0.999999, 1.000001, 1.01, 1.5, 2.0, 3.0, 2.5e-3,
           0.0375, 0.06, -0.5, -1.0, -4.4934094579, -10.0, 7.725251836937707,
           30.0, 1000.0)


def form_factor(z: float) -> str:
    with mpmath.workdps(200):
        x = mpmath.mpf(z)
        if x == 0:
            v = mpmath.mpf(1)
        else:
            v = 3*(mpmath.sin(x) - x*mpmath.cos(x))/x**3
        return mpmath.nstr(v, 50, min_fixed=-mpmath.inf, max_fixed=mpmath.inf)


def main() -> None:
    data = dict(
        description=('F(z) = 3 (sin z - z cos z)/z^3, F(0) = 1, at 200 working '
                     'digits, stored to 50 significant digits; z the exact '
                     'double'),
        mpmath_version=mpmath.__version__,
        generator='tests/fixtures/make_void_noise_p1s_references.py',
        b2=[dict(z=repr(float(z)), F=form_factor(float(z))) for z in Z_B2],
        extra=[dict(z=repr(float(z)), F=form_factor(float(z))) for z in Z_EXTRA])
    OUT.write_text(json.dumps(data, indent=1) + '\n')


if __name__ == '__main__':
    main()
