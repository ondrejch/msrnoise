# Time-domain noise solver (`msrnoise.time_domain`)

Card TASK-20261025-03 P1. This document describes the time-domain library
of the noise-output front end: given a `msrnoise.noise_sim.NoiseSystem`
(the same semi-discrete system the frequency-domain kernel
`K[omega, detector, mode]` is built from), the module drives it with a
sinusoidal perturbation in time and reports the detector's complex gain
against the frequency-domain kernel of the same system. It is the
independent time-domain leg of the verification of the frequency-domain
kernel of `noise_sim`, which P1 verifies against `noise_sim.kernel`; a
system built on the same `NoiseSystem` class by other parts of the
package is compatible. The module is a library: it has no command
inside the package, no case schema, and no CI step. The runs of record
are section 12.

## 1. Conventions

- The harmonic convention is `exp(+i omega t)` everywhere, as in the rest
  of the repository: a real signal of amplitude `A` is
  `Re{A exp(+i omega t)}`. A detector response that lags its driving term
  by a positive delay carries the phase `arg K < 0`, matching the
  `S_de = S exp(+i omega tau)` orientation of
  [SPACE_TIME_NOISE.md](SPACE_TIME_NOISE.md), section 15.

## 2. The semi-discrete system and its deviation form

The base system is the same one `noise_sim` builds. For a flowing system
it is the finite-volume neutron-plus-precursor block
(`flowing.coupled_block`); for a stagnant system it is the noise block
(`operators.noise_block`). All variables are cell averages, detectors and
modes are the `noise_sim` rows resp. columns, and the frequency-domain
kernel of the base system, which the time-domain gains are compared
against, is `noise_sim`'s kernel built on the same `NoiseSystem`.

Write the state as `x = x0 + dx`, where `x0` is the steady state of the
base system and `dx` is the deviation. The equation below drops `A0 x0`:
it takes `x0` to balance the unperturbed block, so the unperturbed run is
`dx = 0` exactly (N-2, part iii). Only the flux part `phi0` of `x0` is
used, because `dA` acts on the flux columns. With `A0` the real system block
at `omega = 0` and open inlet, `M` the mass matrix (diagonal: `1/v_g` on
the neutron rows, `1` on the precursor rows), `L` the exact loop-delay
operator on the inlet row of each precursor family, and `dA(t)` the
perturbation of the system matrix, the deviation obeys

```
M d(dx)/dt + A0 dx + L[dx](t) = -dA(t) (x0 + dx) + q(t)
```

with `q(t)` the explicit source perturbation. The right-hand side is kept
exact, including the `(dx)` factor of the perturbation, so the solver can
also be exercised on nonlinearity (below, M-1 and N-1); for the sinusoidal
gain measurements of P1 the deviation is small and the linear part
dominates.

### 2.1 The two bases

- `system` (default): the base state and matrix are exactly the given
  `NoiseSystem`, steady state included, so the linearized solver is the
  time-domain form of the system `noise_sim.kernel` solves. The
  finite-volume (FV) system has its own dominant eigenvalue `k_FV`,
  generally not 1. Where `k_FV > 1`, the stepped system has a slowly
  growing mode that a fixed settle window does not remove (section 13,
  item 1); the effect shows in the gain, not as a drift term of the
  `(x0 + dx)` product.
- `fv_critical` (flowing only): every `nu_sigma_f` of the system is
  divided by `k_FV`, with `k_FV` and `phi0` taken from
  `surrogate.lambda_mode` (the discrete dominant eigenpair of the FV
  system). The base system is then an exact discrete steady state, which
  removes the base drift entirely and labels the discrete criticality by
  its own value `k_FV` rather than by an external one. On a stagnant
  system `k_FV = 1` exactly: the call is not refused and returns the
  `system` base, label `system` included, with `k_fv = 1.0` and bitwise
  equal gains.

The P2 linear runs use both bases (section 12); the P1 checks judge the
flowing fixtures with `k_FV > 1` on `fv_critical` (section 13).

## 3. Time stepping

The scheme of record is Crank-Nicolson. Backward Euler is provided as a
first-order control only. The reason is the discrete transfer function a
one-step method applies to a sampled sinusoid: Crank-Nicolson evaluates
the core frequency on the warped grid `omega' = (2/dt) tan(omega dt / 2)`
while the loop delay keeps the true `omega`, so the method holds the
amplitude of the driven response (no numerical damping); backward Euler's
substitution `s = (1 - z^{-1})/dt` has a positive real part for the true
`omega` and damps the response, hence its role as a control whose
deviation from the frequency-domain kernel decreases with `dt` at first
order. Both are used the same way and report which one produced the
record.

### 3.1 The loop delay

The recirculation delay is exact, not interpolated. With a closed loop of
`tau > 0` seconds the step satisfies `dt = tau/m` for a positive integer `m`
(an explicit `dt` whose `tau/dt` is not an integer within 1e-12 relative is
refused). Each precursor family keeps a ring buffer of `m + 1` entries of
its outlet value, the deviation of the last cell, stored at the step times
(the sample of step `j` sits in slot `j mod (m + 1)`). The loop term on the
inlet row of family `i` is `coeff_i = -(u/dx_0) r exp(-lambda_i tau)` times
a stored outlet value from one circuit time earlier: for a step from `t_k`
to `t_{k+1}`, the average of the entries at `t_k - tau` and `t_{k+1} - tau`
for Crank-Nicolson, the entry at `t_{k+1} - tau` for backward Euler. Entries
for `t <= 0` come from the `history` hook, and are zero by default. Nothing
is interpolated: interpolation at the fraction `theta` of a step multiplies
the amplitude of a sampled sinusoid by `sqrt(1 - 2 theta (1 - theta) (1 -
cos(omega dt)))`, a damping of second order in `omega dt`, so the step is
chosen to make every read fall on an entry.

With `tau = 0` on a closed loop the recycle `r` times the outlet value is
an entry of the step matrix, applied at both step times, and no buffer
is used. An open inlet has no loop term.

### 3.2 Step, settle, and window

The step rule is `dt_max = T / N` with `T` the driving period `2 pi / omega`
and `N >= 16` steps per period (256 by default); a closed loop with
`tau > 0` then takes `m = ceil(tau / dt_max)` and `dt = tau / m <= dt_max`
exactly. The settle time is `t_s = max(10 T, 20 T_c)`. The time scale
`T_c` is the larger of two numbers: the circuit time, `tau + L/u` on a
closed loop, `L/u` on a flowing open inlet and 0 on a stagnant system;
and `1/lambda_min` over all precursor families. The 20 `T_c` term is
260 s for the 8 s loop, 900 s for the 40 s loop, and 255.1 s for the
stagnant system. The term `10 T` is the larger one below about
0.24 rad/s (260 s and 255.1 s) and 0.070 rad/s (900 s), computed as
`2 pi 10/t_s`. The run ends at `t_s + 10 T`, and the fit window is
every step time in `[t_s, t_s + 10 T]`. Settling is diagnosed, not
assumed: the settle indicator (section 6) compares the fits on the two
halves of the window.

## 4. Perturbations

A perturbation is one `noise_sim.Mode` (absorption, fission, or external
source) driven by one amplitude law. The per-cell perturbation of a term
is

```
+ coefficient * w_g * scale_g * p_i(t)
```

added to `sigma_a` of group `g` (absorption), to `nu_sigma_f` of group
`g` (fission) or to the neutron source of group `g` (source). Here
`w_g` is the term's group weight and `scale_g` its scale: the base value
of `sigma_a` or `nu_sigma_f` of the group for a relative amplitude, 1 for
an amplitude in 1/cm. The spatial shape `s_i` is inside the
per-cell waveform `p_i(t)`, which for a sinusoid is `A Re(phase_s s_i
exp(+i omega t))`, with `A` the caller-set amplitude and `phase_s` = 1
for the cosine start and `-i` for the sine start. In the deviation
equation of section 2 an absorption or fission term enters through
`-dA(t) (x0 + dx)`, with `dA` carrying `+p` on the group's own flux
diagonal for absorption. Fission perturbs `nu_sigma_f` of the fissioning
group in both places the block carries it: `-chi_p,g (1 - beta_h) p` on
the neutron rows and `-beta_ih p` on the precursor rows, so the
time-domain and frequency-domain kernels see the same operator. A
source term is exactly linear: it enters only through `q(t)` and
bypasses `(x0 + dx)`.

Two starts are provided: the cosine start `p(t) = cos(omega t)` of
record and the sine start `p(t) = sin(omega t)`. Both begin at `t = 0`
from the steady state. The sine start injects the net
`integral sin = 1/omega` into the critical mode, a constant offset whose
product with the perturbation makes the gain deviation first order in
the amplitude and non-monotone in it (card probe p4: a first-order
offset plus a second-order term). The cosine start injects none, and the
probe's deviation is then cleanly second order. The sine start is
therefore reported for phase reference only, and the cosine start is the
one the gains of record use.

Limit of the cosine start (diagnosis, 2026-10-27; owner: "Record as a
stated limit"). The statement that the cosine start injects nothing
holds for real shapes only. The start of an advected wave,
`cos(omega(t - x/u))`, has a nonzero sine part, which injects a net
offset into the critical mode. At 0.1 and 1 rad/s the advected mode gets
a first-order `c0` offset (the deficit in `c0` doubles with A; the
predicted drift over `c0` rises from 1.06 to 2.75 by k = 5). At
10 rad/s the advected mode agrees with the drift prediction at k = 3 to
6 (within -9 % to +1 %, with the other series).

## 5. Detectors

Detecting quantities are `noise_sim.Detector` rows, unchanged: the ideal
in-core rows, with `absolute` giving the perturbation amplitude of the
detector output itself and `own` normalizing by the steady output at the
same row. Electronics transfer is refused (P1 scope); the shipped
`noise_sim` electronics-only path is not entered.

## 6. Gain fit

Over the fit window the time series of one detector is fitted by least
squares to `[cos(omega t), sin(omega t), P_0, P_1, P_2, P_3]`: the two
harmonics of the driving frequency plus the Legendre polynomials of
degree 0 to 3 in the window time mapped linearly to `[-1, 1]`, which
absorb any residual drift. With the cosine start, write the fit as
`a cos(omega t) + b sin(omega t) + drift`; the response amplitude is
`Y = a - i b`, and the measured complex gain is

```
K_TD = Y / A
```

with `A` the driving amplitude (real, so the division sets the phase).
With the sine start the roles swap: `Y' = b + i a` and
`K_TD = (b + i a) / A`. Two diagnostics ride every fit: the residual rms
of the fit over the window, normalized by `|Y|`, and the settle
indicator, `|K_1 - K_2|/|Y|` for the same fit (unit amplitude) on the
first and second half of the window (not a number when a half has fewer
than 8 samples). The indicator is recorded and is not a judged
criterion.

## 7. The discrete kernel

For the linearized system the solver's transfer is exactly computable
without stepping. `discrete_kernel` covers Crank-Nicolson only (its
record has `scheme = 'cn'`); backward Euler has no discrete kernel. With
the warped core frequency `omega' = (2/dt) tan(omega dt / 2)` and the
loop entries `L(omega)` at the true `omega` (the entry of family `i` is
`-(u/dx_0) r exp(-(lambda_i + i omega) tau)`, which is `-(u/dx_0) r` for
`tau = 0`), the discrete kernel is

```
X = [A0 + i omega' M + L(omega)]^{-1} B(omega)
```

with `B(omega)` the `Term.forcing` sum of the mode at `omega`, in the
same orientation as `K[omega, detector, mode]`. The step-based gains of
section 6 converge to `X`, and `X` converges to the frequency-domain
kernel as `dt -> 0`; without a loop, and when `B` does not depend on
omega, it is `noise_sim.kernel` at `omega'`. An advected shape is a
different `B` at `omega'`: on tO at 1 rad/s the two differ by 2.520e-4
(an independent probe, round 1, not of record). The loop's contribution
inside `X` keeps the true `omega`,
which is why only the core terms are warped.

## 8. What the solver inherits

The time-domain solver solves the same problem the frequency-domain
solvers solve, on the same mesh and faces, so it inherits their known
model limitations. The upwind precursor damping of the FV block is
reproduced, not corrected: an advected perturbation carried by the salt
damps in the time domain exactly as the upwind scheme damps it in the
frequency domain, and the verified band and the
`advected_above_omega_res` flag of
[NOISE_OUTPUT.md](NOISE_OUTPUT.md) carry over into every record:
above the advected resolution limit `omega_res` the time-domain result is
as unverified as the frequency-domain one. The finite-volume O(dx) error
of the spatial discretization is likewise reproduced, not corrected.
What this module adds is an independent route in time, an exact loop
delay, and the two-scheme control against the damping artifact; it does
not improve the spatial model.

## 9. API

Card D11's surface, all in `msrnoise.time_domain`:

- `TimeDomainSystem` — the driven system, built by
  `from_noise_system(system, *, base='system')` from a shipped
  `noise_sim.NoiseSystem`. Attributes: `A0` (the real block at
  omega = 0 and open inlet), `M` (the real diagonal mass matrix), the
  loop data, `phi0`, `noise_system`, `base`, and `k_fv`. It carries no
  scheme attribute: the scheme is an argument of the run.
- `Sinusoid(omega, amplitude, start='cos')` — the driving law.
- `integrate(td, mode, forcing, *, dt, t_end, scheme='cn', linear=False,
  detectors=(), window=None, extra_source=None, history=None)` — the
  run; it returns the run's time records and its record, not gains.
- `step_size(td, omega, N=256)` — the step-size rule (section 3.2).
- `settle_time(td, omega)` — the settle rule (section 3.2).
- `fit_gain(t, y, omega, amplitude, start='cos')` — the least squares
  fit over the window (section 6).
- `gain(td, mode, detectors, omega, amplitude, *, N=256, linear=False,
  start='cos', scheme='cn')` — composes the step size, the settle time,
  the window, the integration, and the fit; it returns the gain with its
  record.
- `discrete_kernel(td, mode, detectors, omega, dt)` — `X` alone
  (section 7).
- Since TASK-20261025-03 P3a `from_static_state(state)`, `CellMode` and
  `CellDetector` are new (section 15).
- Since TASK-20261027-03 P3 `from_noise_system`, `settle_time`,
  `integrate`, `gain` and `discrete_kernel` take a keyword-only
  `feedback=`, `fit_gain` takes `step=`, and `augmented_system`,
  `forcing_at` and `sampled_law` are new (section 14.1).

Two caller-supplied hooks are declared test hooks, kept in the public API
because the independent tests of P1 exercise them directly:
`extra_source(t)` returns a full-state vector added to the right-hand
side at time `t`, and `history(t)` returns the loop outlet values for
`t <= 0` (zero for a steady start). They are documented, not internal.

## 10. Refusals

The loader and entry points refuse (rule R-1), each a `ValueError` before
any stepping:

- omega <= 0 or not finite;
- an amplitude that is not finite;
- N < 16;
- a detector carrying an electronics transfer (section 5);
- an advected shape on a stagnant system;
- a complex explicit shape with a general law `a(t)`;
- an unknown `base`;
- a `scheme` other than `cn` or `be`;
- a loop with an explicit `dt` whose `tau/dt` is not an integer within
  1e-12 relative (when `dt` is passed explicitly on a closed loop).

The `fv_critical` base on a stagnant system is not a refusal: the system
base is returned with `k_fv = 1.0` and bitwise-equal gains.

With feedback (section 14) the entry points also refuse: any refusal of
the feedback setup, a different model at call time on a system built
with one, an inlet-temperature mode without a model or on a stagnant
system, an invalid `sampled_law` record or `fs` or a time off its grid,
`settle_time` with `hA = 0`, a chord iteration that does not converge
within 30 increments, `_step_residuals` off the augmented nonlinear
path, and the same `tau/dt` rule for the thermal loop.

## 11. Limits

- The module has no command inside the package, no YAML schema, and no
  CI step. The runs of record are the script in section 12.
- No counting statistics here: the records are deterministic driven responses,
  not sample statistics. Time-domain records of a given spectrum come
  from `msrnoise.synthesis` ([SPACE_TIME_NOISE.md](SPACE_TIME_NOISE.md),
  sections 15-18).
- Velocity perturbations as the linear `VelocityMode` sources of
  section 17 on flowing `from_noise_system` systems, except the
  circuit-wide flow-rate change (`k = 0.0` with
  `loop_transit='modulated'`), which section 18 steps nonlinearly; every
  other velocity mode is a linear source, and no other nonlinear change
  of `u` is available.
- A `from_noise_system` system has per-group coefficients only (card
  OQ-10); a mode's explicit shape may still vary per cell. Multi-region
  coefficients are carried by the per-cell system of section 15.
- Electronics out of scope (section 5).
- The verified band carries over: every record carries the
  `advected_above_omega_res` flag of the underlying `noise_sim` system,
  and results above the flag's `omega_res` are reported, not accepted.

## 12. Runs of record (P2)

The runs are `scripts/time_domain_runs.py` on the four shipped cases,
through `noise_sim.system_from_case`. The linear set is 147 runs
(cosine start, N = 256 and 512, base `system`, and base `fv_critical`
at N = 256 on the flowing cases). The ladder is 302 runs (nonlinear,
N = 256, base `fv_critical` on C2-C4 and `system` on C1, plus the
sine-start and N = 512 repeats the card names). The records are
`00runs/time_domain/2026-10-26/p2/`, one directory per run
(`result.npz` and `manifest.json`) and `summary.json`. They name the
256-core handoff host. The environment on every manifest is Python
3.12.13, numpy 2.5.3, scipy 1.18.1, the OpenBLAS kernel SkylakeX, and
the six thread variables set to 1. The manifest span is the judged
`wall_time`: the span from the earliest `batch_started_utc` in a
directory to its latest manifest write, bound `WALL_LIMIT_S` = 21600 s;
the record's span is 13398.5 s. It is a calendar span, so it includes
time when the batch was not running. It is judged once every planned
run has a manifest (`wall_time` is not judged while a run is missing),
so a complete directory written by two batches can exceed the bound
and exit 1. The linear runs and all but one ladder run were written
at commit `7644a11`. The one exception below was written at `cbf67e9`.

Every judged comparison passed. Several features of the set are
noteworthy:

1. I-1 on all 147 linear runs is between 1.249e-14 and 3.571e-7, under
   1e-6. The largest is `lin__C3__A_case__w0.1__N256__fv`.
2. L-1 at N = 256, base `system`, on all 51 runs is between 6.753e-7
   and 5.533e-5, under 2e-4. The largest is
   `lin__C4__A_uniform__w0.1__N256__system`. Where both N exist and
   the N = 512 error is at least 10 times the N = 256 identity error,
   the ratio `e_256/e_512` on 48 runs is between 3.9988 and 4.0775,
   inside [3.5, 4.5]. Three C3 runs at 0.1 rad/s are below that
   resolution and are not judged: case absorption, `e_256` = 1.167e-5,
   `e_512` = 2.916e-6, `e_I1` = 3.570e-7; fast absorption, the same
   three values to four figures; thermal fission, 1.169e-5, 2.921e-6
   and 3.566e-7.
3. L-1' on all 45 flowing runs at N = 256 is between 1.142e-5 and
   5.503e-5, under 2e-4. `k_FV - 1` is between 8.841e-7 and 1.620e-6.
   The kernel change between the rebuilt system and the shipped system
   is between 2.131e-6 and 8.648e-3.
4. L-2, the 1/cm group-0 absorption with the uniform absolute
   detectors, passed on all 21 runs. The largest error on each case,
   with the finite-volume kernel's own error beside it:

   | Case | Frequency | Solver | Finite-volume kernel | Bound |
   | --- | --- | --- | --- | --- |
   | C1 | 0.001 rad/s | 5.020e-5 | 3.962e-12 | 2e-4 |
   | C2 | 1 rad/s | 1.995e-3 | 1.995e-3 | 2e-2 |
   | C3 | 1 rad/s | 2.064e-3 | 2.057e-3 | 2e-2 |
   | C4 | 0.1 rad/s | 9.380e-3 | 9.355e-3 | 2e-2 |

5. N-1 on the C1 ladder, every k from 0 to 9 and the negative amplitudes
   at k = 2 and 5, at 0.1, 1, and 10 rad/s (36 runs), is between
   6.753e-7 and 6.214e-5, under 2e-4. The largest is k = 0 at
   10 rad/s.
6. Source control on the C2 uniform source mode, 36 comparisons, has
   largest `d_k` = 1.193e-13, under 1e-9. On that mode the linear-range
   amplitudes `a_1e-3` and `a_1e-2` are both 0.32, the top of the
   ladder, at 0.1, 1, and 10 rad/s.
7. On the linear runs the settle indicator is at most 8.740e-7
   (`lin__C2__A_advected__w1__N256__system`). None is above 1e-6. On
   the ladder, 220 of the 301 runs that have a finite indicator exceed
   1e-6. The largest is 0.8014, C3 uniform absorption, k = 0, 0.1
   rad/s. Those indicators are stored with the runs and are not judged.

One ladder run has no gain. `lad__C2__A_advected__w10__k0__pos__N256__cos`
is the advected absorption mode at 10 rad/s, response amplitude 0.32,
N = 256, base `fv_critical`. The deviation flux left the finite range
during the march (`dt` = 2.45398773006135e-3 s, `t_s` = 260 s,
`m` = 3260), so no gain was fit. Because k = 0 has no gain, `a_1e-3`
and `a_1e-2` for this series are read from k = 1 (summary key
`a_delta_k0`). Since `ff07a74` the reading is made (k = 0 is not
finite): `summary` on the stored records gives `a_1e-3` = 0.00125 and
`a_1e-2` = 0.005 on all four detectors at 10 rad/s (a separate check, round 2,
on a byte-identical copy of the records; before `ff07a74` they were
"not available").

The ladder's N = 512 rows carry no reading. The plan has no linearized
run at N = 512 (the ladder's linearized references are at N = 256), so
`lin` is absent from those rows and every reading (`d_k`, `a_1e-3`,
`a_1e-2`, `halving`, and `sign_symmetry`) is "not available".

### 12.1 Diverging ladder runs: the drift of the mean level

Several ladder runs at k >= 1 grow by orders of magnitude. The same
mode at k = 1, amplitude 0.16, has on the uniform detector
`|K|` = 6.124e6 against a linear gain of 1.006, a relative departure
of 6.089e6 (at k = 9 it is 1.350e-4). The halving ratio at k = 1 is
5.558e5 and is labeled "other"; from k = 4 through k = 7 the same
series is labeled "second order in A". The run is finite, and it is
not a nonlinear waveform.

Diagnosis (implementer, 2026-10-27, `fix1/diagnosis.md` under
`00runs/tmp/TASK-20261025-03/P1/implementer/`; reruns on owl at
`512b7c4`, not of record). On a critical base without feedback, a
zero-mean multiplicative perturbation adds a positive mean reactivity
at second order in A (the power-weighted mean `<rho n>`, with `n` the
response). The run then grows exponentially at the delayed-supercritical
rate of that reactivity. It is the model's own response, not a
numerical artifact:

1. C2 advected absorption, 10 rad/s, k = 1: the first-order reactivity
   peaks at 0.331 $ and has zero mean; the second-order mean is
   +0.400 $ (31 times the uniform mode's 0.0128 $ at the same response
   amplitude 0.16) and the instantaneous reactivity peaks at 0.666 $,
   below prompt critical. Measured growth rate 0.0570/s against the
   discrete inhour root 0.0573/s at 0.400 $. Dollars are against
   `beta_eff` = 0.002547 (8 s loop; nominal beta 0.0064).
2. C4 uniform absorption, k = 1: the second-order mean is 0.0114 $
   (1 rad/s) and 0.0128 $ (10 rad/s), peaks 0.197 $ and 0.645 $. The
   drift is large because the 40 s loop sets a 900 s settle time: the
   runs last 963 s and 906 s, and `1 + dy/y0` reaches 9.44 and 11.50
   at the end. Growth 2.42e-3/s and 2.73e-3/s measured.
3. Halving the step changes nothing: the relative change of the
   measured growth rate (`dgamma/gamma` in the diagnosis log
   `diag/logs/dt_convergence.log`) is 7.9e-7 and 9.4e-7 (C2, N = 256 to
   512 and 512 to 1024), 1.5e-5 (C4, 1 rad/s) and 6.9e-5 (C4,
   10 rad/s). An independent one-period estimator, which
   compares with the Floquet exponent of the continuous-time model
   (5.699517e-2 /s), gives 3.8e-6 relative (2.2e-7 /s) between N = 256
   and 512 on the C2 run, 5.3e-6 and 1.6e-6 below the exponent (round 2,
   not of record).
4. Over the 155 ladder points with k = 1 to 9 and `c0` > 1e-6, `d_k`
   follows `exp(gamma2 t_mid) - 1`, from linear algebra alone, with a
   median ratio `d_k/c0` of 1.0075 (range 0.57 to 1.45, the extremes at
   k = 9). The small-rho rate underestimates the growth once the
   second-order mean is not small (ratio 0.665 to 1.011 at k = 2).

Hence on msrnoise's critical, feedback-free model the ladder's `d_k`,
`a_delta` and halving readings measure the drift of the mean level
(second-order mean reactivity times the run length set by the settle
rule), not waveform distortion. The halving ratio of about 4 is the
drift's A^2 law. The source mode has no `dA` and no drift (`c0` below
6e-8).

Owner ruling 2026-10-27, after the results, "Record as model response":
a diverged run at k >= 1 is recorded, not judged, as the non-finite
k = 0 run is. Original rule: a diverging run at k >= 1 is a stop for
the owner and otherwise judged. No rerun. The flag and its threshold:
a nonlinear ladder run has diverged when max |dy/y0| of its reference
detector over the fit window exceeds `DIVERGENCE_THRESHOLD` = 1, or is
not finite. The card gave no number; the threshold was set after the
results and accepted by the owner (2026-10-27, "Accept |dy/y0| > 1");
a growth-rate rule was declined. On the stored records of 2026-10-26
(derived by `summary` from each `result.npz`, records untouched) 280
nonlinear ladder runs have a window and 32 are diverged: 10 at k >= 1
and 22 at k = 0 (diagnosis, "The new flag on the stored records"). The
10 at k >= 1: C2 advected 10 rad/s k = 1 (7.94e6) and k = 2 (12.90,
12.94, both signs); C4 uniform at 10 and 1 rad/s k = 1 (13.42, 11.40);
and the five 0.1 rad/s k = 1 runs (1.538 to 1.616), where the window
mean rise is 0.81 to 0.87.

Host difference. The advected ladder gains on owl differ from the stored
records of the 256-core host by 5e-13 to 1.9e-12 relative (k = 1, 3, 5),
because the amplitude `A_k = a_k/|K_lin,ref|` differs by one ulp
(1.7e-16) between the two hosts. Uniform rows are bitwise equal.

Usage (check against `scripts/time_domain_runs.py --help`):
`linear` and `ladder` require `--host-label TEXT`, the host as written
into every manifest, refused when it holds this machine's host name, a
dotted host-like name, an address, an `@` or a path. `summary.json`
keys: `host_labels`, `divergence` (threshold, rule, `n_read`,
`n_diverged`, `n_diverged_k_ge_1`, `diverged`, `not_available`), and
per reading `diverged_k`. A diverged run fails neither the run nor the
summary.

A run of the plan with no manifest, inside the scope of the command, is
a failure (criterion `missing_runs`, exit 1; the summary key
`n_missing_in_scope` counts them, and `missing_run_ids` lists every
missing id of the plan). `summary` scopes all 449 ids; `linear`,
`ladder` and `--only` scope the ids they selected. A partial directory
therefore fails under `summary` and not under `linear` or `ladder` for
ids outside the command. Before this rule a missing run was listed and
passed. The records of record re-summarized with it
(`00runs/time_domain/2026-11-07/p2-summary-fix`: 449 present,
`n_missing` 0, `n_missing_in_scope` 0) give exit 0, unchanged.

On the other cosine series, N = 256, the reference detector (C1's
`core` detector agrees with it; C3's is `fast`) the linear-range
amplitudes are:

| Series | 0.1 rad/s | 1 rad/s | 10 rad/s |
| --- | --- | --- | --- |
| C1 uniform absorption | 0.005, 0.02 | 0.005, 0.02 | 0.005, 0.02 |
| C2 uniform absorption | 0.005, 0.02 | 0.005, 0.02 | 0.005, 0.02 |
| C2 advected absorption | 0.01, 0.02 | 0.005, 0.02 | 0.00125, 0.005 |
| C2 uniform fission | 0.005, 0.02 | 0.005, 0.02 | 0.005, 0.02 |
| C3 uniform absorption | 0.005, 0.02 | 0.005, 0.02 | 0.005, 0.02 |
| C4 uniform absorption | 0.005, 0.02 | 0.0025, 0.01 | 0.0025, 0.01 |

Each pair is `a_1e-3`, `a_1e-2`. Of the cosine halving labels, 126 are
"second order in A", 41 are "other", 24 are "below resolution", and 1 is
"not available" (the advected run above). These counts include the C1 `core`
rows and the C2 source series (all 24 "below resolution"), as well as the
rows of the table. On the table's reference rows alone a recount gives 106
"second order in A", 37 "other", and 1 "not available"
(`verifier/1/probe/p2_readings.log`).

The sine start, C2 uniform absorption at 1 and 10 rad/s, has
`a_1e-3` = 0.01 and `a_1e-2` = 0.02. Its halving ratios at 1 rad/s run
from 0.358 to 28.0, and at 10 rad/s from 4.15 to 16.2. The record reads
them on the interval [1.6, 2.4]. Every one of the 16 labels is "other".

Pointer, 2026-11-05 (card TASK-20261027-03 P4, branch `feedback-p4`). The
reading of this section stays as written: it is the zero-power reading of
a critical, feedback-free model. The same cosine ladder with the AP-toy
temperature feedback at power, with the same amplitudes `A_k`, is in
[FEEDBACK.md](FEEDBACK.md), section 13. There no k >= 1 run diverged and
none of the 300 nonlinear runs drifts under the whole-period halves of
the owner's ruling of 2026-11-03 (original rule and result in section
13.4 there); the `d_k` of this section's C2 advected absorption series
at 10 rad/s and k = 1, 6.09e+6, is 0.356 at power. The two k = 0 runs
with `max |dy/y0|` above 1 (2.353 and 1.762) read `diverged` in the
summary of record; the first P4 summary had read them `settled`, which
was an error of that summary, fixed in `ada5f0b` (FEEDBACK.md, section 13.5).

## 13. Post-results changes to the P1 checks (2026-10-27)

Five checks of P1 missed their written rules (VERIFICATION.md, rung 30,
"Five checks remain outside the written bounds"). The owner ruled on
each on 2026-10-27, after the results. These are post-results
decisions, not preregistered rules. The diagnosis is the D1 report
`00runs/tmp/TASK-20261025-03/P1/oc-owl/D1/report.md`, with probes and
suite reruns in `D1/logs/`. The tests are `f0f6887`; the logs are
`00runs/tmp/TASK-20261025-03/P1/oc-owl/R1/test-author/logs/`
(`r1b-ta-*`, `probe_*`). None of the changes touches `src/`. Each
item gives the original rule, the ruling, and the new result.

1. I-1 and L-1 on base `fv_critical` where the 64-cell FV has k > 1.
   Original: I-1 (bound 1e-6) and L-1 (2e-4, with its order rule) on
   base `system` for every fixture. Ruling: a fixture whose 64-cell
   `k_FV` exceeds 1 is judged on `fv_critical` with the original bounds,
   `K_disc` and `noise_sim.kernel` built from the rebuilt system; its
   base-`system` values are reported, not judged, and only under
   `MSRNOISE_TD_FULL=1` (item 5). A fixture with k <= 1 stays on
   `system`. The cause (D1, `D1/logs/probe_*.log`): on the open inlet
   at 0.1 rad/s the system's own `k_FV - 1` = 1.331e-5 gives a growing
   discrete mode that the fixed window does not settle. `k_FV` at 64
   cells (`probe_k.log`, rounded to 10 digits):

   | Fixture | `k_FV` at 64 cells | Base judged |
   | --- | --- | --- |
   | tN_1g | 1.000007064 | `fv_critical` |
   | tN_2g | 1.000007055 | `fv_critical` |
   | tZ | 1.000007456 | `fv_critical` |
   | tO | 1.000013307 | `fv_critical` |
   | t0 | 1.000007580 | `fv_critical` |
   | tS | 1 exactly | `system` |

   New result (`r1b-ta-default.xml`, `r1b-ta-full-m1.xml`): tO at
   0.1 rad/s, I-1 1.55e-11 or less on the four non-window modes and
   2.107e-10 on the window mode, L-1 4.993e-5 or less. The reported
   base-`system` values are I-1 5.806e-2 (A_uniform, F_uniform,
   A_window, S_uniform) and 0.2968 (A_advected), and L-1 5.809e-2 on the
   same four and 0.2968 on A_advected (`r1b-ta-full-m1.xml`). Before the
   ruling the test stopped at the first failing mode, so the 0.2968 of
   the advected mode was never shown, nor in the D1 report. The
   values 5.806e-2 and 5.809e-2 were shown before. The cause is the
   same unsettled growing mode, which the weak response of the advected
   kernel shows more strongly. L-1 is at most
   4.993e-5 over all nodes of the default leg. The order ratios
   `e_256/e_512` are 3.568 to 4.044 where judged; the smallest is tZ at
   0.1 rad/s, 3.5678 to 3.5681 over the five modes and the same on both
   bases (3.5679, `probe_l1order_tz.log`). That is a margin of 0.068
   above the lower bound 3.5, which is not wide.
2. L-2 at 256 cells. Original: L-2 on 64 cells for tN 1-G, tN 2-G, and tZ
   (stagnant tS at 64 cells). Ruling: all three flowing fixtures are
   judged on 256 cells, bound 2e-2 unchanged, with the FV kernel's own
   error recorded beside the solver's. Declined: tZ alone at 128 cells,
   and a bound of 4e-2 at 64 cells. D1 found tZ at 1 rad/s, 64 cells,
   at 3.054e-2, equal to the FV kernel alone; the solver matches that
   kernel to 4.79e-5 there. New result: the largest L-2 is tZ at
   1 rad/s, 8.275e-3, with the FV kernel alone at 8.277e-3. Each L-2
   node takes 0.5 to 2.4 s on owl (default leg).
3. The 2-G backward-Euler order judged at (512,1024) and (1024,2048).
   Original: [0.9, 1.1] on the pairs (64,128) and (128,256) for both
   fixtures. Ruling: the 2-G fixture's band is judged on the two pairs
   named, with runs to m = 2048; Crank-Nicolson's band and pairs, and
   the 1-G fixture's two schemes, are unchanged. Declined: dropping the
   band, and widening it. D1 measured the 2-G orders 2.930, 1.619, and
   1.260 on (32,64), (64,128), and (128,256), still pre-asymptotic.
   New result (`probe_mms_orders.log`, `r1b-ta-full-m2.xml`): 1.1198 on
   (256,512), 1.0577 on (512,1024), and 1.0283 on (1024,2048). The last
   pair was not measured before the ruling. Two observations: the
   manufactured-solution error, relative to the maximum of the exact
   deviation, is above 1 at the large steps (2-G
   backward Euler 4.742e4 at m = 32, 8.461e2 at m = 256, 91.7 at
   m = 2048; 2-G Crank-Nicolson 585.9 at m = 32, 8.245 at m = 256;
   1-G backward Euler 72.4 at m = 32, 1.150 at m = 2048), so the
   large-step runs lie far from the asymptotic range; and the orders
   themselves are clean, 2.0261 and 2.0055 for 2-G Crank-Nicolson on
   (64,128) and (128,256). The band is on orders, not on error sizes.
4. I-1's fit with a (-1)^k column. Original: `K_TD` from the solver's
   own gain fit (section 6, the D8 basis). After ruling 1,
   tN_2g at 0.1 rad/s on `fv_critical` was 1.107e-6 against 1e-6
   (base `system`: 1.104e-6). Cause (`probe_i1_2g_diag.log`):
   Crank-Nicolson does not damp the stiff fast group of the 2-G fixture
   (`v` = 1.8e7 cm/s), so a start transient alternating in sign with
   the step index `k` stays in the fit window, with amplitude 4.299e-3
   of `|K|` on the window mode (1.34e-3 on the uniform and advected
   modes). Ruling (2026-10-27, after the first R1 result): I-1's test
   fits the window samples with one extra column `(-1)^k` for every
   fixture and both bases, bound 1e-6 unchanged; the column amplitude
   and the no-column error are recorded. Declined: backward-Euler
   start steps in the solver, reporting tN_2g at 0.1 rad/s only, and a
   bound of 2e-6 for that node. New result (`r1b-ta-default.xml`):
   tN_2g at 0.1 rad/s, window mode, 2.609e-7 with the column against
   1.107e-6 without. It is the largest I-1 of the default leg; every
   other node is between 9.0e-15 (tO, 1 rad/s, F_uniform) and 1.24e-7.
   At 1 rad/s the step is 10 times smaller; the column amplitude of
   tN_2g there is at most 9.681e-5 of `|K|` on the window mode and
   1.933e-6 on the advected mode (the run set behind
   `MSRNOISE_TD_FULL=1`, item 5, `r1b-ta-full-m1.xml`).
   The L-1 order rule keeps the original `e_I1`, that of the solver's
   own fit without the column (the ruling changed I-1's fit only). On
   tN_2g at 0.1 rad/s that choice decides the outcome for all five
   modes: `e_512` is 2.86e-6 to 2.93e-6, against 10 `e_I1` of 3.57e-6
   to 1.11e-5 without the column ("order below resolution", as
   recorded) and 1.23e-6 to 2.61e-6 with it (judged, ratios 3.955 to
   3.975, inside [3.5, 4.5]; verifier probe `p1_order_tn2g.log`, not of
   record). The solver's own gain (section 6) is not changed.
5. The default-leg budget on owl's times. Original: the card's 180 s
   rule for the two default modules, as measured on the handoff host
   (167.61 s, 2026-10-26). Ruling: the rule applies to owl's own
   times, and the reported base-`system` values run only under
   `MSRNOISE_TD_FULL=1`. Declined: a budget of 360 s on owl, and
   keeping the nodes with reporting only. After items 1 to 4 the
   default leg took 182.9 s on owl (`r1b-ta-default-measure.log`);
   the I-1, L-1 and L-1' run set of tN_2g at 1 rad/s moved behind
   `MSRNOISE_TD_FULL=1`, and the default leg took 168.2 s
   (`r1b-ta-default.log`): 59 passed, 42 skipped. With the variable
   set, `tests/test_time_domain.py` took 2156.85 s (94 passed) and
   `tests/test_time_domain_nonlinear.py` 1125.23 s (7 passed)
   (`r1b-ta-full-m1.log`, `r1b-ta-full-m2.log`). The nonlinear
   module's N-1 check stays; its default-leg part is changed in item 8.

Round 2 (tests `e858d8a` and `abe830f`, after review round 1;
logs in `00runs/tmp/TASK-20261025-03/P1/oc-owl/R2/test-author/`) added
the following. Each is a post-results decision or a check added after
the results, not a preregistered rule.

6. Fission N-1. Original: N-1 ran a uniform relative absorption
   perturbation on tS only. Ruling (owner, 2026-10-27, "Add fission
   N-1", after the review of record): N-1 also runs a uniform
   relative fission perturbation on tS, against the two-equation ODE
   with fission perturbed in both places (prompt `(1 - beta) nu_sigma_f
   (1 + p)` and births `beta nu_sigma_f (1 + p)`), with N-1's bound
   2e-4, amplitudes, frequencies and order rule. New result (the
   maximum over the four amplitudes, `probe/fission_n1_F.log` and the
   FULL run): 3.0923e-5 at 0.1 rad/s, 2.6270e-6 at 1 rad/s, and
   6.2334e-5 at 10 rad/s, against 2e-4; the orders are 3.9994 to
   4.0008 (review round 2). The a = 0.02 value at 1 rad/s is
   6.9500e-7. With the delayed births dropped from `dA` (the mutant V2 of
   round 1) the a = 0.08 value at 0.1 rad/s is 1.3762e-3
   (`probe/fission_n1_F_V2.log`).
7. The independent M-1 source and the new checks. M-1's extra source is
   now built from the medium (`M`, the loop coefficient and `dA`), not
   from the solver's own pieces; every `E(m)` is bitwise equal to the
   earlier value. Checks added: `dA` against the D5 construction on
   four fixtures (tZ, tN_2g_looped, tS, and `tX`, a two-family 2-G
   system made for this check); the D7 step and settle pins (`dt`,
   `m`, `t_s` on seven systems, `test_D7_step_and_settle`); the
   sine-start fit (D8) and the
   sine-start L-1 on tS (6.7530e-7 in review round 2); the
   refusals of a non-finite omega and of a zero amplitude (`gain` and
   `fit_gain`, 0 and -0.0); and the cap on the decimation
   (ceiling division, `test_D7_decimation_cap`). The solver changes
   behind them (`ff07a74`) are the zero-amplitude refusal and the
   decimation; the script changes are the checked `--host-label`,
   diverged runs recorded and not judged, and `a_delta` read from
   k = 1.
8. The default-leg budget move. Original: the card's N-1 checks in the
   default leg (item 5). Reason: the leg took 259.2 s with the new
   fission nodes, 198.2 s after moving two nodes and 157.2 s after
   moving three (test comment at `_N1_DEFAULT_SKIP`; the 180 s rule
   is the card's). Now N-1[1.0-absorption], N-1[1.0-fission] and
   N-1[0.1-absorption] run only under `MSRNOISE_TD_FULL=1`; the default
   leg keeps N-1[0.1-fission], which also exercises the fission
   entries of the bilinear term. Result (round 2, native and Haswell
   cross-run): the two P1 modules took 142.0 s and 136.2 s of node
   time.

## 14. Temperature feedback in time (card TASK-20261027-03 P3)

Phase P3 of card TASK-20261027-03 adds temperature reactivity feedback
([FEEDBACK.md](FEEDBACK.md)) to this module. Code: `1504bc4` (feedback
paths, the inlet law, `sampled_law`), `d8123d4` (the private residual
hook, 14.5) and `63ed0ba` (window sample 0, 14.7 item 6). Tests: `170fcbc`
(`tests/test_time_domain_feedback.py`, with later test commits of the
branch `feedback-p3`). The review is
`.collab/reviews/2026-10-30-feedback-p3-claude__claude-opus-5-5-r1.md`
(approve-with-suggestions). The module is still a library with no command
inside the package, no schema, and no CI step, and `scripts/time_domain_runs.py`
is unchanged: the runs of record with feedback belong to P4 of the card.

Status of the numbers below. Bounds are the card's unless a ruling is
stated beside them. Values come from the review (the verifier's own
references, native owl), from the test author's farmed record
(`p3ta-full-d8123d4a-gathered`, Haswell, with its overlap chunk on owl),
or from the card's execution record; each is named where it is quoted.
Development values (the implementer's and the planner's probes) are
labeled scratch and are not of record.

### 14.1 API

All keyword-only, default `feedback=None`, which is the landed solver
bit for bit:

- `from_noise_system(system, *, base='system', feedback=None)` takes a
  `feedback.FeedbackModel`, sets it up on the base system (the rebuilt one
  for `fv_critical`, so the channels and the power map see its medium and
  `phi0`), and carries it with its augmented system. Every refusal of the
  feedback setup (FEEDBACK.md, section 7, R-1) is a `ValueError` here. The
  bases of record with feedback are `fv_critical` (flowing) and `system`
  (stagnant), exact discrete steady states.
- `integrate`, `gain`, `discrete_kernel` and `settle_time` take
  `feedback=`, or use the model the system carries. A different model at
  call time on a system built with one raises.
- With a model, `integrate` adds `theta` (`(Tw, 2 n_T)`, K, the window
  samples of the salt then graphite node temperature deviations),
  `T_outlet` (`(Tw,)`, K, the last salt node), `theta_all` (decimated), and
  `record['feedback']` (the model, the derived thermal data, whether the
  zero short-circuit applies, and the chord iteration counts: largest and
  total, with the step of the largest). `gain` adds `K_T_outlet` (K per
  unit amplitude, the same fit), `alternating` (the coefficients of the
  `(-1)^k` column) and the window samples. `discrete_kernel` adds
  `theta` (`(2 n_T,)`, complex) and `K_T_outlet`.
- `extra_source(t)` returns the augmented vector, `n (G + C) + 2 n_T`
  long. On a delayed loop `history(t)` returns `(C + 1,)` values, the
  precursor outlet values and then the outlet salt temperature in K.
- New public names, beyond the card's `sampled_law`:
  `augmented_system(td, feedback=None)` returning an `AugmentedSystem`
  (`A`, `M`, `B_T`, `coupling`, `T0`, `thermal_loop`, `x0_inf`, `dT_core`,
  `theta_scale`, `T_th`, `is_zero`, and `loop_matrix(omega)`), and
  `forcing_at(td, mode, forcing, t, *, feedback=None)`, the right side
  `f(t)` as `integrate` samples it. They exist so that the checks D-FB
  and U-FB can read the assembled matrices and the forcing. Without a
  model `forcing_at` equals the landed forcing bit for bit. Test hooks,
  not documented as interface: `_force_augmented=True` on `settle_time`,
  `integrate`, `gain` and `discrete_kernel` (runs the augmented path when
  every coefficient is 0.0), and `_step_residuals` (14.5).
- `fit_gain(..., step=None)`: with `step` (the step size) the basis gains
  the `(-1)^k` column, `k = rint(t/dt)`, on the full window and on both
  halves; `step=None` is the landed fit unchanged.

### 14.2 The augmented system and the stepping rule (D8)

With a model the solver steps `z = (dx, theta)`,
`theta = (T_0..T_{n_T-1}, Gamma_0..Gamma_{n_T-1})` in K:

```
M_a dz/dt + A_a z + L_a[z](t) + N(z, t) = f(t)
```

- `A_a = [[A0, B_T], [coupling, T(0)]]` is the closed-loop block of
  `feedback.augmented_block` at omega = 0 without the loop entries, a
  real matrix (D-FB requires its imaginary part to be exactly 0). The
  thermal rows are in the rate form of FEEDBACK.md (each row divided by
  its node heat capacity), so `M_a = diag(M, 1)`.
- `L_a` holds the precursor loop and the thermal inlet entry
  `-Wc/(w_0 M_f) r_T T_out(t - tau_L)`; the thermal entry shares the
  loop time and the ring index `m` of the precursors (tau_L = 0: an entry
  of the step matrix, as for the precursors, 3.1).
- `N` is the bilinear term: `(dA_m(t) + dA_T(theta)) dx` on the neutron
  and precursor rows (the mode and the temperature feedback perturb the
  cross sections), and on the thermal rows
  `-(rate_j/Pi0) sum_{i in N_j} sum_g dnu_sigma_f,g,i(t, theta) dphi_g,i
  dx_i` with `rate_j = gamma P0/(w_j M_f)` (salt) and
  `(1 - gamma) P0/(w_j M_g)` (graphite): the power is bilinear in the
  cross-section change and the flux deviation.
  `linear=True` drops `N`.
- Crank-Nicolson averages `f`, `N` and the loop entries over the step;
  backward Euler is the first-order control. A zero thermal history before
  t = 0, as for the precursors.

Each nonlinear step solves its implicit system by a chord iteration:
one `splu` per step of `M_a/dt + theta_s (A_a + J_N(z_pred))`, with
`theta_s = 1/2` (CN) or 1 (BE), `J_N` the exact Jacobian of `N` and
`z_pred = 2 z_k - z_{k-1}` (`z_0` at the first step). The increments
reuse those factors. An increment is judged by the scaled norm

```
s_j = max(|d dx|_inf/|x0|_inf, |d theta|_inf/dT_core)
```

with `x0 = (phi0, C0)` the steady state and `dT_core = P0/Wc` (stagnant:
`P0/K_s`; 1 K when `P0 = 0`). The step is accepted when `s_j <= 1e-12`,
or when `s_j <= 1e-10` and `s_j > s_{j-1}/2` (the chord has stopped
contracting at the roundoff floor). At most 30 increments are taken, and
the step then raises `ValueError` naming the step, its time and the last
increment. `linear=True` factors once per run and iterates nothing.

With every reactivity coefficient exactly 0.0 (the zero short-circuit) the
neutron and precursor run is the landed loop, bit for bit; the
temperatures are stepped after it by the same scheme, and the settle
rule, window, fit and `discrete_kernel` `K` are the landed ones. This is
exact because `B_T = 0` there.

### 14.3 Settle rule and gain fit with feedback

The settle time is `t_s = max(10 T, 20 T_c, 10 T_th)` with
`T_th = max(M_g/hA, M_f/(Wc + hA))` (stagnant: `Wc -> K_s`). With D10
`10 T_th` is 1790 s: it binds at 0.1, 1 and 10 rad/s, and `10 T` binds at
0.01 rad/s (card, correction of P3; implementer's scratch). A conductance
`hA = 0` has no graphite relaxation time, and `settle_time` raises
`ValueError`. The window is `[t_s, t_s + 10 T]` as before; the fit adds
the `(-1)^k` column of the owner's ruling of 2026-10-27 on I-1
(section 13), because Crank-Nicolson leaves its stiff mode undamped. The
step rule `dt = T/N` and the exact loop delay are unchanged.

The discrete kernel with feedback is

```
[A_a + i omega' M_a + L_a(omega)] z = (b_m(omega), b_T,m(omega))
```

with `omega' = (2/dt) tan(omega dt/2)` and both loops (precursor and
thermal) at the true omega, solved by one `splu` and one step of
fixed-precision refinement on the same factors (route A of FEEDBACK.md,
section 5.2). Backward Euler has none, as in section 7.

### 14.4 The inlet-temperature mode, a general law, and sampled records

Addendum of 2026-10-29 (owner, "Plan it in P3"; written before any run).
`integrate`, `gain` and `discrete_kernel` accept
`feedback.InletTemperatureMode` on a flowing system. Its forcing is
`Wc/(w_0 M_f) a(t)` on the first salt row at each step time, averaged by
the scheme as every forcing is, and nothing on the neutron and
precursor rows; `a(t)` is in K, a `Sinusoid` or a vectorized law.

`sampled_law(x, fs)` returns the law `a(t) = x[k mod N]` with
`k = rint(t fs)`, the record `x` (finite, real, 1-D, `N >= 1` samples)
taken as periodic at `fs` Hz. A time with `|t fs - k| > 1e-9` raises
`ValueError` naming it, as does an `fs` that is not finite and positive.
The intended input is the one-channel record of
`synthesis.synthesize_csd`, built from a one-sided density in K^2/Hz
(SPACE_TIME_NOISE.md, section 15):

```python
x = synthesize_csd(S_band, 4.0, 4096, (1.0e-3, 0.5), 20261029)['x'][0]
law = td.sampled_law(x, 4.0)
```

Refusals (`ValueError`): an inlet mode with `feedback=None` (the message
names the keyword) and an inlet mode on a stagnant system. Correlated
multi-mode records are made by superposition of linear runs, one mode per
`integrate` call. With feedback, a source mode is no longer exactly
linear (its power drives the temperatures), so N-2 (ii) of the P1 checks
applies only with `feedback=None`.

### 14.5 The private residual hook

`integrate` and `gain` take a private keyword-only `_step_residuals`
(default `False`; owner decision of 2026-10-29 on OQ-29, "Add a residual
check"). On, it adds `step_residuals`, a dict of arrays of length
`steps`:

- `iterations` (int64): the chord increments taken;
- `s_last`: the scaled norm of the accepted increment;
- `s_next`: the scaled norm of `d = -lu.solve(R(z_{k+1}))`, the step
  residual `R` evaluated once more at the accepted iterate, with the
  step's right side (the delayed inflow included) and the step's chord
  factors: one extra solve per step, no extra factorization.

Nothing enters `record`, and the state is never changed. It is allowed
only on the augmented nonlinear path (a model, `linear=False`, and not
the zero short-circuit unless `_force_augmented`); elsewhere it raises
`ValueError` naming the keyword. Off, it adds no arithmetic and no key.
`gain` forwards it to its run. It is a test hook, so it has no further
documentation.

### 14.6 Checks

Fixtures: as P1 of TASK-20261025-03 (`tN` 1-G and 2-G, `tZ`, `tO`, `tS`,
64 cells), with the thermal parameters D10 of FEEDBACK.md (section 4),
`nodes` in {1, 'cells'}, `r_T` in {0, 0.5}, production channels, base
`fv_critical` (flowing) or `system` (stagnant). Every check below is
written against a reference built in the test from the card, never from
this module (the verifier's own references agree: review, "Re-derived
criteria"). Default leg: 211 passed and 416 skipped on each kernel in
141.1 s native and 154.9 s Haswell at `170fcbc` (review r1, trigger (b));
at `beea414` 242 passed, 416 skipped, 136.9 s native (review r2; the
card's bound is 180 s). The full leg (`MSRNOISE_FB_FULL=1`) is farmed.

| check | what it judges | bound | value |
| --- | --- | --- | --- |
| D-FB | `A_a + i omega M_a + L_a(omega)` against `feedback.augmented_block`, omega 0.1, 1, 10; `A_a` real | 4 eps | 0 eps (review, 9 configurations) |
| U-FB | thermal rows of the forcing at 17 times of 1 rad/s against `A Re(b_T exp(i omega t))` | 1e-14 of `max|b_T| A` | 4.0e-16 (review) |
| I-FB | linear gain against `K_disc` at omega' (loops at omega), omega 0.01 to 10 rad/s | 1e-6 | worst 4.19e-7, tN 2-G `nodes=1`, `r_T` 0.5, 0.01 rad/s (review; a settle residual); review sample 3.5e-12 and 1.05e-7 at 0.1 rad/s |
| L-FB | same runs against `feedback.kernel` at omega, N = 256 (rulings 14.7, items 1 and 2) | 2e-4 | worst 1.687e-4, tZ `cells`, `T_inlet`, 10 rad/s (card record); review 1.69e-4 |
| N-FB | `tS` at power against an independent 0-D ODE (DOP853, rtol 1e-12), a in {0.32, 0.08, 0.02, 0.005}, omega 0.1, 1, 10 | 2e-4; order [3.5, 4.5] | review, a = 0.32 and 0.08 at 0.1 rad/s: 2.27e-5 and 2.34e-5 at N = 256, 5.7e-6 at 512, ratio 4.000; window means 5.8e-6 |
| NW-1 | chord increments per step | 30 | at most 6 (review) |
| Z-TD | `feedback=None` and an all-zero model bitwise the landed module | bitwise | 12 of 12 run directories of the owl subset (6 linear, 6 ladder), 9 of 9 `gain` and `discrete_kernel` sets, 10 workflows (review) |
| R-TD | refusals (a model the setup refuses, a non-converging step, `tau_L/dt` not an integer) | raises | met |
| IT-1 | law `a(t) = A cos(omega t)` against `Sinusoid` (linear and nonlinear); `sampled_law` at `k/fs` | 1e-12 of the window maximum; bitwise | 0.0 difference; bitwise (review) |
| IT-2 | sampled record, 14 runs, `Y_j = K_disc,j X_j` in band `[1e-3, 0.5]` Hz | 1e-6 | passes 14 of 14 (review, native); development 1.0e-12 and 7.9e-12 on two fixtures (scratch) |
| IT-3 | refusals of an inlet mode and of `sampled_law` | raises | met |
| M-FB-0 | S1, S2 of 14.7, item 3 | S1 <= 0; S2 <= 0.1 | S1 -5.5625e-3 (tZ), -5.5835e-3 (tN); S2 tN max 4.6938e-2, integral 4.4014e-2; tZ 1.0807e-2, 1.5972e-2 (review) |
| M-FB | CN and BE orders on the judged pairs (14.7, item 3) | CN [1.8, 2.2]; BE [0.9, 1.1] | tZ CN 2.0014, 1.9999, 2.0000; BE 0.9972, 0.9986, 0.9993; tN CN 2.0000 (three); BE 0.9986, 0.9993, 0.9997 (review; judged and reported pairs) |
| RC-FB | `s_next` at every step of every M-FB and N-FB run | 1e-10 | at most 1.81e-13 (review), 1.80e-13 over 48 N-FB runs and 1.50e-14 over 16 M-FB runs (farmed record) |

The orders and amplitudes come with these readings. N-FB's `a` is a
response amplitude, as in N-1 of TASK-20261025-03: the mode amplitude is
`A = a/|K|` with `K` the zero-power kernel of the base on the uniform
`own` detector, which on `tS` gives mode amplitudes of 1.6e-3 to 2.5e-3 at
a = 0.32 (implementer's scratch). The N-FB window means are judged
against `2e-4 max(|m_ODE|, 1e-3 a)`. RC-FB's bound 1e-10 is D8's own
roundoff floor and was fixed before the probe that measured its power
against the mutants (planner probe p7, scratch). The farmed record rehashes
clean (1255 manifest entries, 627 of 627 passed; its overlap chunk on owl
Haswell equal). It ran the test module `84c4273a...`, not the committed
`f09cfee0...`; they differ only in the reference Newton of `_step_ind`
(SuperLU, Jacobian every 4 increments, a raise on non-convergence), which
runs only in default-leg tests that the committed module passed native and
on Haswell (review, REV-170fcbc-01). The mutant record is 44 mutants
killed (MT1 to MT14, MX1 to MX16, TA1 to TA14) plus the passing control;
the card's MT2 (one chord increment) is killed by RC-FB (the review's own
run: `s_next` 2.856e-4 at 9361 of 9854 steps), and the card's MT14 (the
residual evaluated at the predictor) by RC-FB as well (7.625e-2 at all
9854 steps). The gain of N-FB does not see MT2.

### 14.7 Post-results rulings and the redesign

These are decisions made after results. Each states the original rule,
the ruling and its date, and the new result. None was preregistered.

1. STOP-1, L-FB for the inlet mode on `nodes='cells'` at 1 rad/s.
   Original: bound 2e-4 at N = 256. Result: 7 pairs between 2.20e-4 and
   3.58e-4, order 4.00 (implementer's smoke, scratch): Crank-Nicolson's
   frequency warp acts on the advective phase of the salt transit. Owner
   ruling, 2026-10-29, "Judge them at 2N": the bound 2e-4 is kept and
   those pairs are judged at N = 512; the N = 256 value is recorded, and
   their order rule reads N = 256 and 512 as before. Result: every pair
   passes (tZ `cells` `T_inlet` at 10 rad/s: 6.102e-4 at N = 256, 1.526e-4 at
   N = 512; review r2 and the test author's re-read of the farmed record).
2. STOP-2, the L-FB order rule at 0.01 rad/s on the 8 s loop. Original:
   `e_256/e_512` in [3.5, 4.5]. Result: 3.063 = (7/4)^2 on 40 pairs,
   because `step_size` snaps `dt = tau/m` with m = 4 at N = 256 and 7 at
   N = 512 (scratch). Owner ruling, 2026-10-29, "Order from actual dt":
   the observed order is `p = log(e_1/e_2)/log(dt_1/dt_2)` with the
   snapped steps, the band unchanged and read as a halving ratio
   `2^p` in [3.5, 4.5] (p in [1.807, 2.170]).
3. STOP-3, M-FB. Original (history, not judged): `tZ` and 2-G `tN` with
   every state component manufactured as in M-1 of TASK-20261025-03
   (`f(t) = t^2 (exp(-t/2) + 0.2 sin(2 t + 0.3))`, 32 cells, loop 2 s,
   r = 0.9, `r_T` 0.5, `nodes='cells'`), a combined absorption and
   fission mode of A = 0.05 at 2 rad/s, CN order in [1.8, 2.2] on
   m = (64, 128) and (128, 256), backward Euler in [0.9, 1.1] on
   (512, 1024) and (1024, 2048). Result (implementer's smoke, built from
   the module's own pieces, not independent and not of record): 2-G `tN`
   CN at m = 64 and 128 stopped on D8, the discrete solution already 55
   times off by step 48; `tZ` BE orders 0.735 and 0.805. Diagnosis (the
   planner's, scratch probes p1 to p6): on 2-G `tN` the mode drives the
   reactivity past prompt critical (frozen-time rightmost root +10.25/s at
   zero power, +6.93/s with D10), so the instability belongs to the mode;
   on `tZ` the linearization is stable and the shortfall comes from the
   scaling, since each component had O(1) amplitude, so the precursor
   deviation was about 7.5e+3 (`tZ`) and 1.4e+4 (2-G `tN`) times its
   physical scale. Owner ruling, 2026-10-29, "Planner redesigns M-FB"
   (declined "Drop 2-G tN"): the redesign below, written before any run
   of it.

   Redesign (card, "P3 addendum: M-FB redesign"). Same fixtures and base
   `fv_critical`, horizon [0, 4] s, `dt = tau/m`. Component c of the
   manufactured state is `0.05 s_c Phi_c(x_j) f(t)`, with the scale `s_c`
   the block's own steady scale (`max_j |phi0_g,j|`, the largest delayed
   source over `lambda_i` per family, and `P0/Wc` = 22.222 K for salt
   and graphite). The mode is a combined absorption plus fission,
   group 0, uniform, relative, `Sinusoid(2.0, 0.01, 'cos')` (owner,
   OQ-27, "A = 0.01"; declined 0.02). The extra source is written by the
   test from the base system and D2, D4, D8. The error `E(m)` is the
   worst block's maximum relative to that block's own maximum over every
   step in (0, 4]; the observed order is `log2(E(m)/E(2m))`.

   Fixture validity (M-FB-0), by the test's own assembly with the loops at
   their omega = 0 values: S1, the maximum over t of the rightmost root of
   `det(s M_a + A_a + J_N(z_m(t), t) + L_a e^{-s tau})` is <= 0 with D10;
   S2, with every coefficient 0.0 (the mode alone) the integral of
   `max(alpha, 0)` over [0, 4] is <= 0.1 (a margin for the frozen-time
   argument). Planner values (scratch, p5 and p6): S1 -5.583e-3 and
   -5.563e-3 per s; S2 integral 3.19e-2 (tN) and 1.16e-2 (tZ) with the
   delay collocated, 4.40e-2 and 1.60e-2 on the 0.02 s grid with
   `L_a(0)`. The original construction gave S1 +6.88/s and S2 +10.25/s on
   `tN`.

   Pairs (owner, OQ-28, "1/2 and 1/8"; declined 1/4 and 1/20): the coarse
   step of each judged pair satisfies `nu_r dt <= 1/2` (CN) and
   `<= 1/8` (BE), `nu_r` the resolved frozen rate (45.32/s on `tN`, the
   prompt fundamental; 12.83/s on `tZ`, the upwind transport). Set by
   hand from a leading-term model of a mode at `nu_r`, with a budget of
   0.05 in the order. Judged pairs:

   | fixture | CN | BE |
   | --- | --- | --- |
   | `tZ` | (64, 128), (128, 256) | (512, 1024), (1024, 2048) |
   | 2-G `tN` | (256, 512), (512, 1024) | (1024, 2048), (2048, 4096) |

   2-G `tN` was (64, 128), (128, 256) for CN and (512, 1024),
   (1024, 2048) for BE before the rule moved them. One coarser pair per
   scheme and fixture is reported, not judged. A judged order outside its
   band, a non-convergence of D8, or `E` below 1e-9 at the finer step
   stops for the owner; pairs do not move again. Result: every judged
   order inside its band (table in 14.6).
4. RC-FB (owner, 2026-10-29, OQ-29 "Add a residual check"; declined "No
   new check"). The orders of M-FB cannot see MT2: one chord step
   from the second-order predictor leaves a per-step error of order
   dt^5, below CN's dt^3. The residual check of 14.5 and 14.6 does. The
   bound is D8's floor, and the landed code sits at least 550 times below
   it (review).
5. Outlet temperature in L-FB, at 2N. The test author added an L-FB
   check on `T_outlet` that the card does not list. Original: bound 2e-4
   and the order rule at N = 256, reported only after it failed on 32 of
   368 full-leg pairs (all `cells` pairs at 1 rad/s, 2.1e-4 to 3.54e-4,
   and the `tZ` inlet mode at 10 rad/s, 6.10e-4; review). Cause: the
   outlet carries the transit phase `omega tau_c` directly, and the warp
   of Crank-Nicolson shifts it by about `omega tau_c (omega dt)^2/12`
   = 2.5e-4 at `omega dt` = 2 pi/256 for `tau_c` = 5 s; the order ratio
   is 3.99 to 4.00 (review). The neutron detectors see the transit only
   through the feedback path. Owner ruling, 2026-10-30, "Judge at 2N like
   STOP-1" (declined "Keep it report-only"), post-results: the bound 2e-4
   and the order rule are kept, every `nodes='cells'` pair at 1 and
   10 rad/s is judged at N = 512, the set fixed from the cause before any
   rerun, both N recorded. The discrete identity I-FB on `T_outlet` stays
   at N = 256. Result: the verifier's own runs at 2N pass on every
   pair, the worst 1.526e-4 (`tZ` `cells` inlet at 10 rad/s; review r2).
   The test author's re-read of the farmed FULL record finds 92 units in
   the 2N set, 32 of which exceed 2e-4 at N = 256, and at most 1.526e-4
   at N = 512; native samples of the committed test (the test author's 2
   nodes and the verifier's 9) all pass. The farmed run predates the
   committed module (REV-beea414-01): no full run of the committed
   module exists yet.
6. Window sample 0, a change to the landed path. Original (TASK-20261025-03
   and the feedback path as first committed): `integrate` with a window
   starting at t = 0 stored `np.empty` as sample 0, so the first window
   sample was uninitialized memory (review, REV-1504bc4-01: with a
   `tau = 0` loop, 16 cells, `window=(0, 1)`, `y[0]` was 0.98744442 and
   `theta[0, 0]` 4.817e-311, where the zero initial state gives 0; not of
   record). No check, `gain` or run of record reaches it, since their
   windows start at `t_s > 0`. Owner ruling, 2026-10-30, "Fix both in P3"
   (declined "New path; backlog landed"): when the window starts at
   t = 0, sample 0 is written from the zero initial state (time 0,
   detectors 0, `theta` 0) in the landed, the zero and the feedback
   paths, commit `63ed0ba`. The same commit stores the complex step
   state of a `tau = 0` loop into real arrays only when its imaginary
   part is exactly 0, removing a spurious `ComplexWarning`
   (REV-1504bc4-02) with the stored values unchanged. Z-TD is
   unchanged: P1 fixtures 520 of 520 for four configurations, owl subset
   1982 and 45949 leaves, 259 workflow npz members bitwise against
   `170fcbc` (implementer's record in the execution record).

### 14.8 Limits

1. The chord iteration is capped at 30 increments per step. At large
   reactivity swings per step it contracts slowly: on `tS` at 0.1 rad/s
   with a mode amplitude of 0.08 or 0.32 (the mode amplitude, not N-FB's
   response amplitude) the chord contracted by about 0.6 per increment and
   needed about 50 in a step replay, where a full Newton iteration
   converged in about 5, and the step raised `ValueError` (the prompt
   bursts there were 10 to 100 times `P0`). With the cap raised to 1000
   the a = 0.32 runs still failed (absorption went to NaN at step 178;
   fission ended with an increment of 469 at step 59), so a larger cap is
   no remedy (implementer's scratch, not of record). The solver refuses;
   it does not return a wrong state. The runs of record stay at
   amplitudes where the chord converges (largest count 6 in the
   review's runs).
2. D8's convergence is absolute in units of `|x0|_inf`. When the
   deviation is much larger than the steady state, the floor 1e-10
   `|x0|_inf` is below the roundoff of the iterate and the step cannot
   accept: at a deviation near 1e5 `x0` (a zero-power supercritical
   swing, A = 0.01, with `_force_augmented`; implementer's probe) the run
   stopped on the floor. A limit of the card's D8 rule, not of the code;
   no check is affected.
3. The outlet temperature carries the warp error of 14.7, item 5, at
   N = 256: about 2.5e-4 at 1 rad/s on a 5 s transit.
4. With `P0 = 0` the temperature scale of the convergence test is 1 K, an
   edge case without a check.
5. The settle rule needs `hA > 0`. The zero short-circuit does not.
6. Inlet-mode forcing is one mode per call and library only (no YAML,
   no command, P4 unchanged, owner OQ-25).
7. Every limit of sections 8 and 11 carries over: the upwind damping, the
   verified band and the `advected_above_omega_res` flag are those of the
   underlying system, and the thermal rows' own upwind flag
   `omega_T` (FEEDBACK.md, section 5.6) applies to the thermal records.
8. No run of record with feedback exists yet: the closed-loop linear set
   and the at-power ladder are P4, and the comparison with at-power MSRE
   behavior P5.

## 15. Per-cell systems (card TASK-20261025-03 P3a)

Branch `td-p3a`, code `f71db9d` on master `3893cc5`, tests
`tests/test_time_domain_cells.py` at `4bc6436`. The checks of this
section are written in the card; the values quoted below are measured
by that module and by the verifier's own recomputation (review
`.collab/reviews/2026-11-19-td-p3a-claude__claude-opus-5-5-r1.md`,
round 1). The landing suite and the cross-run results are in 15.4
and in `docs/VERIFICATION.md`, rung 72.

### 15.1 Constructor

`from_static_state(state)` takes a `surrogate.StaticState` (from
`lambda_mode`, `static_state`, or `flowing_state`) and returns a
`TimeDomainSystem` with `base='fv_critical'`. The pieces are:

1. `k_fv = state.k` and `phi0 = state.phi0`, with the steady precursors
   `state.C0`;
2. `A0`, the real block of `flowing.coupled_block_arrays` on
   `state.problem` with `nu_sigma_f / k`, at omega = 0 and an open
   inlet; the loop data (`loop_time_s`, `return_fraction`) come from the
   problem, and `M` is the mass matrix of section 2;
3. a criticality check, rebuilt in this module (not imported from the
   private function of `surrogate`): `||A(0) x0||_inf <= 1e-9
   ||F x0||_inf`, with `A(0)` including the state's loop, `x0 = (phi0,
   C0)`, and `F x0` the prompt fission and precursor production of
   `nu_sigma_f / k`.

It refuses (`ValueError`) an argument that is not a `StaticState`, a
`phi0` that is not positive, a state that fails the criticality check,
and any `feedback=` (not accepted: this phase has no feedback).

### 15.2 `CellMode` and `CellDetector`

`CellMode(kind, values, name=None)` has `kind` in `'absorption'`,
`'fission'`, and `'source'`. `values` is a real, finite array of shape
(G, n), per unit amplitude:

| kind | `values` | enters as |
| --- | --- | --- |
| `absorption` | change of `sigma_a`, 1/cm | `dA` on the group's diagonal |
| `fission` | change of the critical system's `nu_sigma_f`, 1/cm | both places the block carries it, as `perturb_matrix` |
| `source` | neutron source | the neutron rows, exactly linear |

`CellDetector(weights, name=None)` reads `y = sum_{g,i} w_gi dphi_gi`
with `w` real (G, n); it is absolute and never divided by a steady
value. A per-cell system takes only these two classes, and a
`from_noise_system` system refuses them; the other way round,
`noise_sim.Mode` and `noise_sim.Detector` are refused by a per-cell
system, with a message that names the constructor. A fission mode that
touches only cells with `nu_sigma_f = 0` in every group is refused.
`integrate`, `gain`, `discrete_kernel`, `fit_gain`, and `step_size` take
them otherwise unchanged, with the `cos` and `sin` starts and
`linear=True` or `False`. The nonlinear path keeps the bilinear term
`-dA(t)(x0 + dx)` of section 2, with `dA` built per cell.

### 15.3 Settle rule and record

The settle time is the rule of section 3.2 with the system's `L/u` and
loop. One case differs: a state with `problem['u'] ==
surrogate.STAGNANT_U` exactly and an open inlet takes the stagnant rule
`T_c = 1/lambda_min` (no families: 0), because its `L/u` is huge (2.2e9 s on `tP`: 22 cm at 1e-8 cm/s; 1.2e10 s
on F1.4's 120 cm slab) and would make a run impossible. The record names the rule
used (`settle_rule`). A per-cell record carries no
`advected_above_omega_res` flag, since no advected shape exists there,
and states `verified_band_rad_s: null`; the verified band of section 11
does not carry over, and no band is claimed. `gain` on a per-cell system
keeps the fit of section 6; the `(-1)^k` column of the Crank-Nicolson
scheme enters through `fit_gain(..., step=dt)`.

### 15.4 Checks (fixed in the card, before the results)

The fixtures `tP` (3 regions of 8 cells, 2 groups, 2 families, stagnant
limit), `tPf` (the same with `u = 20` cm/s and a loop), and `tP1` (one
region's data in all three) are defined in the card. The criteria are:

1. C-D1: `A0 + i omega M + L(omega)` equals
   `flowing.coupled_block_arrays` at omega within 4 eps of the largest
   entry, and `A0` is bit for bit the omega = 0 open-inlet block.
2. C-I1: the linearized cosine-start gain equals the discrete kernel
   built in the test, within 1e-6 relative.
3. C-L1: the same runs equal a direct frequency-domain solve within
   2e-4 relative at N = 256, with an error ratio e_256/e_512 in
   [3.5, 4.5].
4. C-L1s: F1.4's mode and detector against `surrogate.noise_kernel`
   at 10 rad/s, N = 256, within 2e-4.
5. C-E1: on `tP1`, the per-cell and `from_noise_system(...,
   base='fv_critical')` systems give `A0` and `M` equal within 4 eps
   and linear gains within 1e-10.
6. C-N1: see 15.5.
7. C-R1: the refusals of 15.1 and 15.2, and non-(G, n) shapes.

Measured values (test module at `4bc6436`; review round 1). Default
leg on owl, native kernel: 62 passed, 4 skipped; with
`MSRNOISE_TD_FULL=1` on tnas: 66 passed. C-I1 at most 3.96e-8; C-L1 at
most 2.62e-5. The verifier's own recomputation gives C-I1 at most
5.25e-8 and C-L1 at most 4.74e-5 (both at 0.1 rad/s), with order ratios
from 3.568 to 4.001 over 0.1, 1, and 10 rad/s. C-L1s on tnas:
7.18e-6 relative to `surrogate.noise_kernel`. The module kills 33
mutants (the card's 8 and the implementer's 14 among them; the
verifier's own mutants die too; table in the review). Existing
`time_domain` outputs are unchanged: 5653 arrays and 2002 records equal
byte for byte to those of `3893cc5` (review, R-2').

The 0.1 rad/s FULL nodes for `tP` and `tPf` (review finding
REV-4bc6436-01) pass.
Gateway job 20261119T151146Z-bd2d7166 ran on worker 2; the `tPf`
order-ratio minimum is 3.5660, a margin of 1.9 % over the floor of 3.5.
The trigger (b) cross passed (native 508, Haswell 507, 0 failed), and so
did the landing suite (job 20261119T161924Z-4f18c8c3, worker 4, 21410
passed; S4 and S8 are the known site rows).

### 15.5 Post-measurement ruling on C-N1 (2026-11-19)

Original definition (card, written before any run): on `tP`, the
absorption mode at 10 rad/s, response amplitudes a in {0.08, 0.02,
0.005} of the detector's steady value, with the distance `|G(a) -
G_lin|` falling by a factor in [3.5, 4.5] "per halving pair". The
amplitudes step by a factor of 4, not 2, and a second-order response
falls by a factor of 16 per such step. The implementer's measurement
(development, not of record) gave `|G(a) - G_lin|/|G_lin|` of 0.1163,
6.885e-3, and 4.351e-4, whose ratios are 16.9 and 15.8, outside the
band. This was found before any test existed.

Owner's decision, 2026-11-19: halve the amplitudes. C-N1 now uses a in
{0.08, 0.04, 0.02}, so a second-order response falls by about 4 per
step and the band [3.5, 4.5] stands. The declined option was to keep
the amplitudes and move the band to [14, 18]. The ratios at the ruled amplitudes
are 4.18 and 4.04 in the test module (relative differences 0.11627,
0.027791, and 0.0068852 on tnas) and 4.24 and 4.14 in the verifier's
own integrator (review, round 1); both lie in the band.
The
second part of C-N1, equal nonlinear gains on `tP1` and the
`from_noise_system` path within 1e-9, is unchanged (development: the
states are bitwise equal).

### 15.6 Limits

- No feedback and no velocity perturbation on a per-cell system.
- The base of a per-cell system is `fv_critical`, with the finite-volume
  `k_FV = state.k`.
- A stagnant per-cell system is judged on the stagnant settle rule only
  for `u == STAGNANT_U` exactly with an open inlet; any other state
  takes the rule of section 3.2.

## 16. Comparison with FEMFFUSION's F1.4 record (card TASK-20261025-03 P3b)

`tools/femffusion_time_domain.py` runs the per-cell time domain of
section 15 on the model of FEMFFUSION's F1.4 test and compares it with
the P8 record. The method, units, criteria, and development values (not
of record) are in
[DIFFUSION_SURROGATE.md](DIFFUSION_SURROGATE.md), section 12.15. The run
of record (phase P3c) is in 16.1 to 16.5 below.

### 16.1 Run of record (card TASK-20261025-03 P3c)

Branch `td-p3c` (base master `5bd7acd`): driver
`scripts/femffusion_td_farm.py` (`a41ac97`), the eps_dt pin of 16.4
(`7fe1282`), tests (`385e38c`). The tool is
`tools/femffusion_time_domain.py` of P3b, unchanged except for that pin.
The 28 units (24 nonlinear, 2 linearized, 2 frequency-domain) ran as one
chunk of one gateway job: map `td-p3c-ff-2026-11-20` (map sha256 prefix
`c00b7c67`), necluster worker 9, Haswell kernel, 28 processes, 124.8 s,
exit 0. One chunk, because `summary` reads one run directory whose unit
manifests all carry the sha256 of one `femffusion.json`. The owl overlap
repeated all 28 units with the cluster chunk's kernel forced
(`OPENBLAS_CORETYPE=Haswell`), 6 processes, 555 s. The overlap
tolerance (`tolerance-v2.json`, sha256 prefix `9cc27d11`) was fixed
before the run.

Records (all under `00runs/`): `time_domain/2026-11-19/p3-femffusion/`
(assembled run), `p3-femffusion-summary/` (`summary.json` sha256 prefix
`3e88d200`, exit 0), `p3-femffusion-overlap/` and
`p3-femffusion-overlap-summary/`; gathers
`td-p3c-ff-2026-11-20-gathered{,-overlap}/`. Source of every number
below: the `summary.json` of the run of record. Records name the worker
by index only.

The units read the P8 record through the shipped subset
`00runs/time_domain/2026-11-19/p3c-p8-subset` (10 files, sha256
prefix `e58c7c46`), sha256-equal to the P8 record's files. The
`p8_record` path in `summary.json` names the job clone's copy, which
no longer exists.

### 16.2 Criteria

The card fixed the criteria and their bounds before any run; none was
changed. `eps_FF(A) = eps_dt(A)/|G_FF(A)|`, all gains at division 2048.

| Criterion | Reading | Bound | Verdict |
|-----------|---------|-------|---------|
| F-TD.0 finite, `Delta R_6(0) = 0` | 24 of 24 | exact | pass |
| F-TD.0 step error, 6 small-ladder runs | 1.65e-7 to 8.09e-7 | 1e-4 | pass |
| F-TD.1 `K_ms` against `c K_FF`, 1 rad/s | 6.789e-5 | 2e-4 | pass |
| F-TD.1 same, 10 rad/s | 6.915e-5 | 2e-4 | pass |
| F-TD.2 small ladder, 1 rad/s | 4.000e-4 (all 3 A) | 1.59e-3 | pass |
| F-TD.2 small ladder, 10 rad/s | 2.816e-4 (all 3 A) | 8.44e-4 | pass |
| F-TD.3 `G_ms(6.25e-5)` against `K_ms`, 1 rad/s | 1.581e-4 | 2e-4 | pass |
| F-TD.3 same, 10 rad/s | 2.733e-5 | 2e-4 | pass |
| F-TD.4 first ladder, 5 judged runs | 2.8e-4 to 4.9e-4 | 8.55e-4 to 1.90e-3 | pass |
| F-TD.4 `nl__w1__A0.01` | 8.63e-4 | 3.21e-3 | diverged: recorded, not judged |

Notes.

1. F-TD.0: the largest step error is 8.09e-7 (1 rad/s, A = 2.5e-4), a
   factor of 120 below its bound.
2. F-TD.2: the bound depends on A (`3 eps_FF + 2e-4`): 1.59e-3 at
   1 rad/s and 8.44e-4 at 10 rad/s with these values. The readings,
   4.0e-4 at 1 rad/s and 2.8e-4 at 10 rad/s, are the same at the three
   amplitudes to 3 digits. The card's expectation (not a criterion) was
   1.4e-4 to 3.2e-4; the 1 rad/s reading is above it.
3. F-TD.4: each judged reading is at most 0.34 of its bound (the
   largest, 10 rad/s at A = 1e-2, 3.40e-4 against 9.96e-4). The
   diverged run is the 1 rad/s, A = 1e-2 point, the hardest one (OQ-16);
   its difference from FEMFFUSION's gain is 8.63e-4 (bound 3.21e-3),
   recorded and not judged, by P2's ruling. The criterion
   passes on 5 of 6 items (`n_judged` 5, `n_diverged` 1).
4. F-TD.1 and F-TD.3 agree with the planner's probe of the card
   (6.79e-5, 6.92e-5), and the direct per-cell solve differs from
   `K_ms` by 5.8e-12 and 8.8e-12 (reported).

The comparison is solver against solver on identical data at amplitudes
where the model has no feedback. It verifies neither code's physics.

### 16.3 Overlap on owl

All 28 units gave a `result.npz` bitwise equal to the cluster's, judged
under `tolerance-v2.json` (gather `of_record` true,
`td-p3c-ff-2026-11-20-gathered-overlap/gather.json`, sha256 prefix
`80e6dae0`). The overlap summary (exit 0) differs from the run of
record only in the reported ratio `K_cell_vs_K_ms` at 1 rad/s
(5.794884566615728e-12 against 5.794884566615729e-12, 1 ulp), a libm
`abs` effect of the kind in 16.4; it is a reported value.

### 16.4 First attempt, the stop, and the 1-ulp pin

The first map (`td-p3c-ff-2026-11-19`, worker 2) stopped before any unit
ran, with exit 2 and `PinError: f14-small/f14-small.json: eps_dt at
omega 1, A 6.25e-05 is not |G(1024) - G(2048)|`. Its label is spent and
its gather (not of record) is kept at
`00runs/td-p3c-ff-2026-11-19-gathered`. Cause, from a probe that is not
of record (`td-p3c-hypot-probe`, worker 6 and owl): the tool recomputed
`eps_dt` as `abs(G(1024) - G(2048))` and required bitwise equality
with the stored value (P3b judgment call 3, stricter than the card).
CPython's `abs(complex)` calls libm `hypot`, which glibc 2.35 replaced.
Owl (glibc 2.39) differs from the stored value in 0 of 12 cases, the
worker (glibc 2.34) in 5 of 12, each by exactly 1 ulp.

Post-results decision (owner, 2026-11-20, "Accept 1 ulp in that check";
the owner declined running P3c on owl instead). Original rule: bitwise
equality of the stored `eps_dt` with `|G(1024) - G(2048)|`. New rule:
the stored value is accepted within 1 ulp (`EPS_ULP_MAX = 1.0`,
`eps_ulps` in the tool, commit `7fe1282`); a larger difference is still
refused (exit 2). The criteria F-TD.0 to F-TD.4 were not changed. The
refined rule was not preregistered; it
changes only the pin check that precedes the run.

### 16.5 The tool that read the records

The run of record executed the tool at `7fe1282` on the worker.
`summary` was run with master's tool (`042221d`, as the summary record
names it), which differs from `7fe1282` only in the eps_dt pin; the
tool file is byte-identical at `5bd7acd` and `042221d`. The summary
rerun with the branch's tool (`7fe1282`, `028627f`) gives a
`summary.json` identical to the stored one apart from `code`,
`written`, and `runs`, for the run and for the overlap.

Post-results change of the F-TD.2 rule. The summary of record
(`3e88d200`) came from the P3b tool, which exempted a diverged run from
judgment on both ladders (F-TD.2 and F-TD.4). The card exempts F-TD.4
only: it judges F-TD.2 at each omega and each A of the small ladder.
After the results, review finding REV-3ae0255-01 found the wider
exemption, and commit `ad179f8` restored the card's rule (a diverged
small-ladder point now fails F-TD.2). This restores the preregistered
rule; no bound was changed. `summary` with the head tool, run on both
P3c record directories, exits 0 with F-TD.0 to F-TD.4 all passing.
F-TD.2 has 0 diverged of 6 judged, and the largest small-ladder peak
`|dR6/R6|` is 0.0093, against the flag at 1. The rerun's `summary.json`
files equal the stored ones apart from `code.tool_sha256`, `runs`, and
`written`.

Since TASK-20261223-01 (F34) `summary` refuses (`UsageError`, exit 2) a
unit whose manifest names another `unit` than its directory, or whose
`kind`, `omega`, `A`, `div`, or `linear` differs from the directory name (a
failed unit's manifest holds `unit` only). Before, two swapped unit
directories were accepted. The summaries of the run of record and of its
overlap are unchanged but for times, paths, and code identity.

### 16.6 Driver command lines

`scripts/femffusion_td_farm.py run|assemble|tolerance-spec`
(`docs/reference/surrogates.md`, "Time domain against FEMFFUSION"): `run` is the gateway
entry point and writes into `{out}` each unit's `result.npz` and one
`chunk-driver.json` (the tool's text records verbatim with sha256);
`assemble` rebuilds the tool's run directory on owl from them, checking
every sha256; `tolerance-spec` writes the overlap spec.

## 17. Linear velocity modes (card TASK-20261025-03 P4a)

Since P4a the solver takes the linearized fuel-speed forcings of
[BENCHMARKS.md](BENCHMARKS.md), "Velocity forcing options
(TASK-20261025-06)", as source modes of a flowing `from_noise_system`
system. The mode is linear only here; the nonlinear circuit-wide flow
change is section 18 (P4b).

### 17.1 API

- `VelocityMode(k='advected', velocity_form='advective',
  loop_transit='unmodulated', name=None)` is a frozen dataclass. The
  amplitude of a run is `du` in cm/s, so the perturbed speed is
  `u + du exp(-i k x) exp(+i omega t)`. `k='advected'` means
  `k = omega/u` at the true omega (the pattern is carried by the salt);
  any other `k` is a finite real number in rad/cm, taken as given.
  `k = 0.0` with `loop_transit='modulated'` is the circuit-wide flow-rate
  change. An unknown option, a boolean, a complex, or a non-finite `k` is
  a `ValueError` at construction.
- `velocity_source(td, mode, omega)` returns the forcing per unit
  amplitude (`du` = 1 cm/s): `b_n` (G, n), `b_C` (C, n), `source_inlet`
  (C,), the assembled `B` (n_state,) complex, `C0`, `k`, `omega`, `u`,
  and a record. It calls `perturbations.velocity_forcing_fv` on the
  system's own steady state (`phi0` and `C0`, the precursors of the
  block's own solve with the loop at omega = 0; for `fv_critical` the
  rebuilt base, with `nu_sigma_f` divided by `k_FV`). `B` holds `b_n` on
  the neutron rows, `b_C` on the precursor rows, and `(u/dx_0)` times
  the inlet term of family `i` on cell 0 of that family, as
  `flowing.solve_coupled` does with `source_inlet`.
- With a `Sinusoid`, `integrate(..., linear=True)` drives
  `A Re(phase_s B exp(+i omega t))` with no `dA` term (the source is
  linear and the system factors once). `discrete_kernel` and
  `gain(..., linear=True)` take the mode; a `VelocityMode` on
  `discrete_kernel` needs no flag, since that kernel is the linear one.
  `record['velocity']` carries the mode data of the run.
- `amplitude = 0` is allowed in `integrate` (the unperturbed run), and
  refused by `gain`, as before.

### 17.2 The four forcing combinations and the refusals

The two options of `velocity_forcing_fv` give four combinations:

| velocity form | loop transit | at `k = omega/u` | at `k = 0.0` |
| --- | --- | --- | --- |
| `advective` | `unmodulated` | default | allowed |
| `advective` | `modulated` | allowed | circuit-wide flow change |
| `conservative` | `unmodulated` | allowed | allowed |
| `conservative` | `modulated` | allowed | circuit-wide flow change |

`'modulated'` needs a loop and is refused at use without one, by
`velocity_forcing_fv`. The conservative form with a fluid-carried `du`
implies a carrier-density change that the model does not carry; it is a
sensitivity option (AGENTS.md, NRH 31).

Each of the following is a `ValueError` before any stepping:

1. a per-cell system, or a stagnant one (`u = 0`);
2. a system with feedback, built with it or passed by the call;
3. a general law `a(t)` (a `VelocityMode` takes a `Sinusoid` only);
4. `linear=False`, for every mode but the circuit-wide one (`k = 0.0`
   with `'modulated'`, which P4b steps nonlinearly, section 18). The
   message names the missing consistent 1-D state of a fluid-carried `du`
   (BENCHMARKS, caveat D3, owner decision OQ-20);
5. every refusal of `velocity_forcing_fv` (an unknown option, a
   non-finite `k` or omega).

### 17.3 Criteria as ruled

The card fixed six checks before the results: V-U1 (`B` equals the
test's own `velocity_forcing_fv` call bit for bit, and the forcing at 17
times equals `A Re(phase_s B exp(i omega t_j))` within 1e-14 `A max|B|`),
V-I1 (`|K_TD - K_disc|/|K_disc| <= 1e-6`), V-L1, V-L2, V-E1, and V-R1
(the refusals of section 17.2). The implementer's development probes
(cluster worker 9, Haswell, 84 units; development probes, not of
record) passed V-U1
(forcing within 2.0e-16 `max|B|`) and V-I1 (worst 6.80e-7), and stopped
the phase on three criteria. The owner ruled on each on 2026-11-20,
after the results and before the tests of record; none was preregistered
in the form below.

| Check | Original rule | Probe reading (not of record) | Owner's ruling, 2026-11-20 | Declined |
| --- | --- | --- | --- | --- |
| V-L1 | `|K_TD - K_FV|/|K_FV| <= 2e-4` at N = 256, order ratio in [3.5, 4.5] | 10 of 36 cases above, max 2.71e-4 at 1 rad/s; at N = 512 at most 6.9e-5; order ratios 3.93-4.03 | same bound judged at N = 512; order ratio still required | 4e-4 at N = 256; order ratio only at 256 |
| V-E1 | advective and conservative gains equal exactly at `k = 0`, `'modulated'` | differ by 2.8e-15 to 1.5e-14 relative | equal within 1e-12 relative | 1e-13 relative |
| V-L2 | within 2e-2 of `propagating_reference_cell_averages` on 256 cells; stop if the FV alone fails | FV against reference 2.5e-2 to 5.3e-2 at `k = 0`, up to 0.76 advected at 10 rad/s; solver against its FV within 5.2e-4 | judged: the FV error falls at first order from 256 to 2048 cells (each doubling's ratio in [1.6, 2.4], at `k = 0` and on the advected case where resolved), and the solver tracks its FV within 1e-3; the 256-cell errors against the reference are reported, not judged; refined later the same day, section 17.7 | 2e-2 at 2048 cells at `k = 0` only; report only |

Sources: card TASK-20261025-03, owner rulings and P4a stop entry of
2026-11-20; probe numbers from the implementer's notes
(`00runs/td-p4a-i1-vprobe1/`), development probes, not of record.

V-E1 is ill-posed as written: at `k = 0` with `'modulated'` the two
forms' `b_C` differ by roundoff (63 or 64 entries, 2.9e-14 to 4.1e-14 of
`max|b_C|`), and forcing exact equality would break V-U1's bit-for-bit
match to `velocity_forcing_fv`.

### 17.4 The Crank-Nicolson frequency warp (V-L1)

The scheme of record steps the core with the warped frequency
`omega' = (2/dt) tan(omega dt/2) = omega (1 + (omega dt)^2/12 + ...)`,
while the loop entries keep the true omega (section 7). With
`dt = T/N`, `omega dt = 2 pi/N`, so the core frequency is shifted by
`(2 pi/N)^2/12 = 5.0e-5` of itself at N = 256. A response dominated by
the loop delay and the transport phase, as the velocity responses are,
amplifies that shift, and the kernel deviates from the frequency-domain
one by up to 2.71e-4 (probe, not of record). The deviation falls by a
factor of 3.93 to 4.03 per doubling of N, the second-order signature, and
`|K_TD - K_disc|/|K_disc|` stays small in the same cases (V-I1), so the
time stepping reproduces its own discrete kernel; the offset belongs to
the scheme, not to the solver. Hence V-L1 is judged at N = 512.

### 17.5 The finite-volume first-order convergence (V-L2)

The FV of `flowing.solve_coupled` is first order with upwind precursor
rows, and the reference `propagating_reference_cell_averages` carries no
mesh error of its own. On the tZ fixture at `k = 0` the FV error
against the reference at 1 rad/s falls as 3.96e-2, 2.01e-2, 1.01e-2,
5.06e-3 from 256 to 2048 cells (probe, not of record; ratios about 2).
On an advected mode at 10 rad/s the upwind damping is large above
`omega_res` of section 11 (tN_1g advected: error 0.763, 0.584, 0.380,
0.218 at 256, 512, 1024, 2048 cells, same probe). The time-domain solver
shares that discretization and
matches its FV within 5.2e-4, so the 256-cell disagreement with the
reference is the FV's, as the ruling of section 17.3 judges it.

### 17.6 Limits

- Linear only, except the circuit-wide flow change of section 18.
- A fluid-carried shaped `du` has no consistent nonlinear 1-D state
  (BENCHMARKS, caveat D3).
- Flowing `from_noise_system` systems only; no feedback.
- `C0` is the base system's own steady precursors; `fv_critical` systems
  are rebuilt for it.
- The tests are in section 17.7; no run of record exists for P4a.

### 17.7 Post-results ruling on V-L2(i) and the test results

The owner's first V-L2 ruling (section 17.3) judged the FV order (i) at
every case "where resolved" without fixing what resolved means. After
the tests were written (2026-11-20, "Judge where resolved"), the owner
fixed it as follows.

1. Original wording of V-L2(i) (section 17.3): the ratio of the FV error
   per doubling of the cell count, 256 to 2048, lies in [1.6, 2.4].
2. Ruling: that order is judged only where
   `omega^2 dx_256 L/(2 u^2) <= 0.1` (`dx_256` the cell width at 256
   cells), for every `k`; it has the form of the single-pass upwind
   damping estimate of [FEEDBACK.md](FEEDBACK.md), section 5.6. At
   1 rad/s it holds, and the ratios are 1.96-1.99 (judged). At 10 rad/s
   it fails, and the ratios are recorded, not judged. At `k = 0` they
   are 1.06, 1.22, 1.45 on tZ and 1.10, 1.33, 1.60 on tN_1g; for the
   advected default 1.22, 1.32, 1.50 on tZ and 1.31, 1.53, 1.74 on tN_1g
   (the k = 0 ratios are the card's entry of 2026-11-20; the advected
   ones are the FULL junit's `L2_FV_ratios[adv_adve_unm]_reported`,
   td-p4a-ta1-full1).
   Part (ii), the solver against its FV within 1e-3, is judged at both
   frequencies (worst 5.2e-4).
3. Declined: judging 10 rad/s from 1024 cells.

The tests are `tests/test_time_domain_velocity.py` (`f89414e`; 68 nodes).
Of record, on the card's entry of 2026-11-20:

1. The full module passes 68 of 68 on a worker (cluster worker 5).
2. The trigger (b) cross passes on both kernels, 584 tests each (Haswell,
   worker 0; native SkylakeX, worker 12 of class c02), with identical
   worst margins.
3. Worst margins against the bounds: V-U1 2.7e-16 of 1e-14; V-I1
   6.68e-7 of 1e-6, a factor of 1.5 only (the card's own bound; the
   probe's 6.80e-7 of section 17.3 was a development probe); V-L1 6.8e-5
   of 2e-4; V-E1 1.4e-14 of 1e-12; V-L2 tracking 5.2e-4 of 1e-3; V-L2
   order ratios 1.96-1.99 in [1.6, 2.4].
4. 35 mutants are killed; mutant MV6 is approximated.
5. V-U1's bit-for-bit match holds on the solver's own `C0`. An independent
   `C0` differs by at most 4.3e-15 relative, but the `B` built from it
   differs by 2.9e-14, since the conservative form differences `C0`
   across cells; so `C0` is judged separately within 1e-12 (the test
   author's call, not an owner ruling).

The numbers of sections 17.4 and 17.5 are the implementer's development
probes and are not of record; those of this section are the tests'.

The default test run defers the 10 rad/s time-domain runs to
`MSRNOISE_TD_FULL=1`, to keep the module within the card's 3-minute
budget; the card names only the 0.1 rad/s runs behind FULL, so this
is a further deferral. In the landing suite the velocity module has 64
passed and 5 skipped; the 5 skipped are the 10 rad/s nodes behind FULL.

## 18. Nonlinear circuit-wide flow-rate change (card TASK-20261025-03 P4b)

Since P4b the solver steps the circuit-wide flow-rate change without
linearizing it: the speed is `u(t) = u0 (1 + a p(t))` in the core and the
loop alike, the advection of the precursors and the inlet coupling follow
it, and the loop delay follows the fluid. The mode is the one of section
17, `VelocityMode(0.0, loop_transit='modulated')` (either velocity form,
which are the same system here), run with `linear=False`. Code `1eb71d5`
(branch `td-p4b`, stacked on `td-p4a`).

### 18.1 API

- `Sinusoid(omega, du, start)` gives `a = du/u0` and `p(t)` the cosine or
  sine of the start; `|a| < 1` is required. `FlowStep(amplitude)` is a
  frozen dataclass giving `p(t) = 1` for `t >= 0` (`u0` before) with
  `amplitude` = `du` in cm/s, finite, 0 allowed. It is taken only by the
  nonlinear circuit-wide run on a delayed loop with `m=`.
- `integrate(td, mode, law, ..., linear=False, N=None, m=None)`: the
  step is set by exactly one of `N` (the `Sinusoid` rule `T/N` of section
  3) or `m` (the number of fluid steps per loop circuit,
  `ds = tau0/m`). `m=` is a judgment call of the implementer, since V-M1
  names `m` directly and a `FlowStep` has no period. `dt` now defaults to
  `None`; it is required (`ValueError`) on every other path, and `N=` or
  `m=` is refused there. `gain(..., linear=False)` takes `N` as before
  and reports `out['dt'] = ds`.
- The output adds `clock`: the step times `t` (steps + 1), the steps `dt`
  (steps), `eps = u(t_k)/u0 - 1`, the realized loop time `loop_time`
  (`None` on a loop with `tau = 0`), `ds`, `m` and `a`. `record['clock']`
  gives `dt_min`, `dt_max`, the realized loop time over all steps and
  after the first circuit (`k >= m`), the largest residual of the clock
  solve and its largest iteration count; `record['velocity']` the mode.
- `extra_source(t)` is evaluated at the clock's `t_k`, and `history(t)` at
  `t_j = j ds` (`j <= 0`).
- `linear=True` is P4a's source mode on the uniform step, unchanged.

### 18.2 The fluid clock

With `s(t) = int_0^t u(t')/u0 dt'` (`s = t` for `t <= 0`), the steps are
uniform in `s`: `ds` is `tau0/m`, or `step_size(td, omega, N)` for a
`Sinusoid`, and `t_k` solves `s(t_k) = k ds` by a safeguarded (bracketed)
Newton iteration to `1e-14 max(k ds, ds)`, else `ValueError`. The fluid
that enters the core at `t_k` left the outlet at `t_(k-m)` exactly, so
the ring buffer of section 3 is used unchanged, with no interpolation of
the history. With `t_k = k ds + delta_k`, the step is
`dt_k = ds + delta_(k+1) - delta_k`, the realized loop time is
`tau_k = tau0 + delta_k - delta_(k-m)`, and the decay over the loop is
`exp(-lambda_i tau_k)` per family. The core is stepped by
Crank-Nicolson over `[t_k, t_(k+1)]` with the operator at both ends
(backward Euler the control), one factorization per step. The residual
equation, with `A_u` the `u0`-proportional entries of `A0` on the
precursor rows and `Lam` the loop term, is the module docstring's
"Nonlinear circuit-wide flow-rate change". With `a = 0` every `delta_k`
is exactly 0.0, so the step times are those of P1 bit for bit and `dx`
stays 0.

Interpolating a history on a uniform step would end the exact-delay
property of P1 for these runs; the card chose the fluid clock instead
(OQ-19).

### 18.3 Refusals

Each is a `ValueError` before any stepping: `|a| >= 1`; a `dt=` argument;
both or neither of `N` and `m`; `m` on a loop with `tau = 0`; a
`FlowStep` with `N`, on a loop with `tau = 0`, or on any other path;
`linear=False` on any velocity mode but the circuit-wide one (shaped `du`
has no consistent nonlinear 1-D state, BENCHMARKS caveat D3, OQ-20); an
open inlet; and the refusals of section 17.2 (per-cell, stagnant,
feedback, a general law). A scheme other than `cn` or `be` is refused as
before. The P4a refusal test for the circuit-wide mode no longer holds
by design, since that mode is accepted nonlinearly.

### 18.4 Criteria as ruled

The card fixed five checks before the results: V-N1 (linear limit),
V-M1 (manufactured solution with a moving delay), V-C1 (constant shift),
V-Z1 (`a = 0`), and V-R2 (refusals, R-2', suite). The implementer's
development probes stopped the phase on V-N1 only. The owner ruled on it
on 2026-11-20, after the results and before the tests of record. The
ruling is a post-results decision, not a preregistered rule.

| Check | Original rule | Development probe, original rule (not of record) | Owner's ruling, 2026-11-20 | Re-probe under the ruling (not of record) | Declined |
| --- | --- | --- | --- | --- | --- |
| V-N1 | on tN 1-G, tN 2-G and tZ, 1 and 10 rad/s, cos start, `a` in {2e-2, 1e-2, 5e-3}: `d(a) = |G(a) - G_lin|/|G_lin|` falls by [3.5, 4.5] per halving where above 1e-7, and `d(5e-3) <= 2e-4` | 1 rad/s passes (ratios 3.59-4.10, `d(5e-3) <= 2.6e-5`); 10 rad/s fails on all three: ratios 3.06 and 2.72 (tN 1-G), 2.85 and 2.49 (tN 2-G), 5.46 and 0.96 (tZ), `d` above 1e-7 throughout | "Judge the +-a even part": the same ratio and the same bound on `E(a) = |(G(a) + G(-a))/2 - G_lin|/|G_lin|`, at 1 and 10 rad/s; the odd part `(G(a) - G(-a))/2` is reported with its window dependence | passes on all 12 sets (3 fixtures, 2 frequencies, 2 bases): even-part ratios 3.959-4.057; `E(5e-3)` at most 2.62e-5 (1 rad/s) and 1.51e-7 (10 rad/s) | "Judge 1 rad/s only"; "Investigate first" |

Sources: card TASK-20261025-03, P4b stop entry and owner ruling of
2026-11-20; probe numbers from the implementer's notes (the records
`00runs/td-p4b-i1-probe1/` and `00runs/td-p4b-i1-diag1/`, the summaries
`vn1_summary.txt` and `diag1_summary.txt`, and `00runs/td-p4b-i1-ruling1/`,
`ruling1_summary.txt`, in the implementer's scratch `logs/`). All are
development probes at Haswell on a worker, N = 256, `G_lin` the P4a gain
at the same N; none is of record.

At 10 rad/s, tZ's second ratio is not judged under the ruling, since
`E(5e-3) = 9.5e-8` lies below the 1e-7 floor (the ratio reads 4.000).

The other three checks held in the probes: V-M1 CN order 1.9987-2.0000 on
tZ and 2.0002-2.0031 on tN 2-G (backward Euler 0.997-0.9995); V-C1 the
loop times for `k >= m` within 2.2e-16 relative of `tau0/1.1` and `dt`
within 1.9e-14 of its mean; V-Z1 `dx == 0` and `t == k ds` bit for bit.
The loop times before the first circuit (`k < m`) run from `tau0` down to
`tau0/1.1`, since the fluid left before `t = 0`; V-C1's "every realized
loop time" is therefore read as `k >= m`, and the record gives both
ranges. The owner ratified this reading after results on 2026-11-21
(ruling 'Ratify the reading'; declined: leaving the reading
unratified). The card's original reads: "every realized loop time equals
`tau0/1.1` within 1e-12 relative". The test judges `k >= m` against
`tau0/(1+a)` and `k < m` against `k ds/(1+a) + (m-k) ds`. R-2': the P4a
probe arrays (5653, 2002 records) and the workflows (4 `run_case`, V5, V9,
5 `run_noise`, `verify_review`) are bitwise equal to those of `b9d68b9`
apart from the recorded provenance fields. The suite on a worker read
22237 passed, 3 failed: two cluster-filesystem tests, and the P4a
refusal node of section 18.3 (by design).

### 18.5 The odd part and the second harmonic

The original V-N1 failed because `d(a)` holds a term first order in `a`,
independent of the step. On a signed set (`a` = +-0.02 to +-0.0025, N = 256
and 512; development probe, not of record), the odd part
`|G(a) - G(-a)|/(2 |G_lin|)` divided by `a` is constant in `a` and equal at
N = 256 and 512 (tN 1-G at 10 rad/s: 5.41e-5 and 5.38e-5). It also does not
shrink with the step, so it is not a time-discretization error, and the
solver reproduces its own equation at second order (V-M1, with its own
residual). Under the ruling, `odd/a` is 2.2e-4 to 5.8e-4 at 1 rad/s and
4.5e-5 to 8.0e-5 at 10 rad/s, constant in `a` for tN and slowly varying
on tZ at 1 rad/s.

The implementer's first reading was that the nonlinear response of a
critical system never becomes stationary, so that a baseline drift leaks
into the cosine and sine columns of the fit of section 6; the owner's
ruling of 2026-11-20 (section 18.4) calls the odd part the "drift leak".
Review round 1 (`.collab/reviews/2026-11-20-td-p4b-claude__claude-opus-5-5-r1.md`,
REV-4846d65-01) found that label inaccurate; the ruling's text stands as
recorded, and the even part is still the judged one. The reading, from the
reviewer's refit of the same runs (tZ `fv_critical`, N = 256, `a` = 0.01,
windows `[j t_s, j t_s + 10 T]`; not of record):

1. The odd part `(G(a) - G(-a))/2` is `a` times the fit of the `a^2`
   second harmonic `y2` of the response. That harmonic leaks into the
   fundamental through the cubic trend columns, which are not orthogonal
   to `cos 2 omega t` and `sin 2 omega t` over a window whose phase
   `2 omega t0` varies (1.27, 2.53, 3.80 rad for `j` = 1, 2, 3 at
   1 rad/s), hence the irregular window dependence.
2. Adding `cos 2 omega t` and `sin 2 omega t` to the basis removes it.
   `odd/a` for `j` = 1, 2, 3 at 1 rad/s on tZ falls from 2.7e-4, 2.9e-3,
   1.5e-3 (the section 6 basis; `ruling1_summary.txt`) to 3e-7, 3e-7,
   5e-8; on tZ at 10 rad/s from 4.5e-5 to 7.9e-11. A trend of degree 8
   (P0-P8) does not help (3.7e-3, 8.4e-3, 5.3e-3 at 1 rad/s).
3. The `a^2` mean drift is real, but nearly linear over a window, so the
   P1 column absorbs it. It shows in the even part as the secular growth
   `even/a^2` = 1.00, 1.96, 2.92 for `j` = 1, 2, 3 on tZ at 1 rad/s (and
   0.45, 0.84, 1.23 on tN 1-G), not in the odd part.
4. The window mean's odd part is no first-order mean (dc) shift: the P0
   coefficient's odd part per unit `a` is about 1e-8 for tN 1-G at
   10 rad/s, 7e-8 to 2.9e-7 for tN 1-G at 1 rad/s, and up to 1.5e-6 for
   tZ at 1 rad/s with `a` = 0.02, shrinking with `a`
   (`diag1_summary.txt`).
5. The sine start enlarges the odd part by a factor of 8.6 to 10.1 (tN
   1-G) and 37 to 61 (tZ), the start effect of the card's D5
   (development probe).

The odd part is a fit-basis artifact, not an error of the solver, and is
reported, not judged. The even part has no such leak at this order: its
ratio is the second-order one the criterion asks for.

### 18.6 Judgment calls

1. `m=` beside `N` (section 18.1) and `FlowStep` without a period.
2. V-C1's "every realized loop time" is judged for `k >= m` (section
   18.4); ratified by the owner after results, 2026-11-21, 'Ratify the
   reading' (declined: leave the reading unratified).
3. V-N1 is judged on `E(a)` under the ruling; `G_lin` is `gain(...,
   linear=True)` at the same N, and each `d` or `E` is the largest over
   detectors (uniform absolute per group).
4. The ratio is judged at a halving only where the smaller `E` exceeds
   1e-7 (the card says "where it exceeds 1e-7").
5. V-M1's window is `[0, 4]`: the run overshoots to 4.0087 at m = 32 to
   128, and the test author restricts to it.

### 18.7 Limits

- Only the circuit-wide flow-rate change is nonlinear; every other
  velocity mode is linear (section 17).
- The odd part of the fit depends on the window through the second
  harmonic (section 18.5); compare `G(a)` against `G_lin` through the even
  part only.
- No feedback, no per-cell or stagnant system, no general law, no run of
  record (P4c is the optional runs phase).
- Tests of record (`tests/test_time_domain_flow.py`, `de0da4f`, `7532cdc`): trigger
  (b) cross run 641 tests (554 passed, 87 skipped), 0 failed on both legs (Haswell worker 6,
  SkylakeX c02 worker 12); FULL module 54 passed on worker 0 (review:
  also worker 17, SkylakeX); 35 of 35 mutants killed (card
  `.collab/tasks/TASK-20261025-03.md`; review REV-4846d65-02). Test
  author's judgment calls: the `t0` fixture (zero-delay loop, r = 0.5);
  a scaled V-M1, since the card's V-M1 as written lets mutant MX4
  survive; tZ at 10 rad/s has `E(5e-3)` = 9.50e-8, within 5% of the 1e-7
  floor, identical on both kernels to 5e-15 absolute.

## 19. Velocity runs driver (card TASK-20261025-03 P4c-i)

`scripts/time_domain_runs.py` has three new subcommands, `velocity`,
`velocity-summary` and `velocity-tolerance-spec`, for the velocity runs
of record of P4c. Code `bb10d81` and the fix `683197a` (branch
`td-p4c`, base master `7fddc3c`); only the script changed, and `linear`,
`ladder` and
`summary` are untouched (run ids, records and exit codes as in section
12). The first run of record (P4c-r) stopped at V-N1r and its 1 rad/s
ladder was rerun under the fix of 19.8 (branch `td-p4c-fix2`, `51addc9`).
The values of record, of the first run and of the rerun, are in 19.9;
19.1 to 19.8 describe the planned set, the criteria and the driver.
Command lines and exit codes are in
[reference/feedback_runs.md](reference/feedback_runs.md), "Time-domain runs of record".

### 19.1 The planned set

The cases are C2, C3 and C4 of section 12 (base `fv_critical`, cosine
start), at 0.1, 1 and 10 rad/s, with the detector sets of P2. There are
315 runs, in 3 chunks of 105 balanced by (case, omega) group.

1. Linear series, 126 runs: six mode forms of section 17 (`adv_unm_kw`,
   `adv_mod_kw`, `con_unm_kw`, `con_mod_kw` at `k = 'advected'`;
   `adv_mod_k0`, `con_mod_k0` at `k = 0.0`) at N = 256 and 512, and at
   N = 1024 at 10 rad/s only (18 runs; 19.2), run with
   `gain(..., linear=True)` and amplitude 1 cm/s. At 1 rad/s the fit
   window is `[2 t_s, 2 t_s + 10 T]` (19.2), not the landed
   `[t_s, t_s + 10 T]`.
2. Ladder series, 189 runs: the circuit-wide flow-rate change of section
   18 (`VelocityMode(0.0, 'advective', 'modulated')`, `linear=False`,
   N = 256) at du = +-a_k u0, k = 0 to 9, plus one linear run per case
   and frequency as `G_lin`. The 63 ladder runs at 1 rad/s (3 cases x 21)
   fit on `[2 t_s, 2 t_s + 10 T]` since the fix of 19.8; the other 126
   ladder runs fit on `[t_s, t_s + 10 T]`.

Run ids are `vlin__<case>__<form>__w<omega>__N<N>`,
`vlad__<case>__w<omega>__k<k>__pos|neg` and
`vlad__<case>__w<omega>__lin`.

### 19.2 Decisions of record

Owner decisions of 2026-11-20 ("Accept all P4c defaults"; card,
OQ-23 to OQ-26). The outline's original definitions, written before P4a
and P4b, are given with each.

| Item | Outline (original) | Decision of 2026-11-20 |
| --- | --- | --- |
| Ladder amplitude (OQ-23) | `a_k = 0.32 x 2^-k` read as P2's response amplitude | relative flow amplitude `a = du/u0`, `a_k = 0.32 x 2^-k`; the response reading would need `|du/u0|` up to 54, and P4b refuses `|a| >= 1` |
| Ladder reading (OQ-24) | `d_k = |G_k - G_lin|/|G_lin|` | even part judged, as ruled for P4b (section 18.4); every point runs at both signs; the odd part is reported with the D8 fit and with the D8 + 2w fit |
| Overlap (OQ-25) | owl, gains bit for bit | c02 under the relative spec of 19.5, owl as fallback with the same spec |
| P4c-r (OQ-26) | run | run after P4c-i lands |

The ladder `a_k` is therefore not P2's rule (`A_k = a_k/|K_lin,ref|`,
section 12). The V-L1 bound is judged at N = 512 as ruled on P4a
(section 17.3), except at 10 rad/s (the first ruling below).

Two rulings of 2026-11-20 followed the first review of the driver
(commit `bb10d81`, plan of 297 runs). Previews of the 108 linear units
showed that the planned run of record could not meet two of the criteria
fixed for it. The previews, and the later ones of the fix, are
development runs, not of record; no value of them is quoted here, and
the values of record are in 19.9. The owner ruled on each
(AskUserQuestion, 2026-11-20); each ruling keeps its bound and changes
the run.

1. **V-L1r at 10 rad/s (REV-bb10d81-01).** Original rule: V-L1r,
   `relmax(K, K_FV) <= 2e-4`, judged at N = 512 at every frequency (the
   bound from the P4a fixtures, not from C2-C4 at 10 rad/s). Ruling,
   "Judge 10 rad/s at N = 1024": the bound stays 2e-4; the 10 rad/s
   linear runs add N = 1024 (3 cases x 6 forms = 18 runs) and are judged
   there, with the order ratio on 512/1024; 0.1 and 1 rad/s stay at
   N = 512, order on 256/512. Declined: a per-frequency bound (5e-4 at
   10 rad/s), and reporting 10 rad/s without judging it. At 10 rad/s
   `e512` and the 256/512 ratio are reported, not judged.
2. **V-I1r at 1 rad/s (REV-bb10d81-02).** Original rule: V-I1r,
   `relmax(K_alt, K_disc) <= 1e-6` with the fit window of the landed
   linear series, `[t_s, t_s + 10 T]`, at every frequency. Ruling,
   "Longer settle before the fit": the bound stays 1e-6; at 1 rad/s the
   window starts at about twice the settle time, `[2 t_s, 2 t_s + 10 T]`.
   Declined: a bound of 2e-6 at 1 rad/s, and reporting 1 rad/s without
   judging it. The factor 2.0 was chosen by a rule written before the
   decay study, except that one development probe preceded the rule
   (C2 `con_mod_kw`, f = 1 to 2.5, with e(2.05 t_s) = 9.6e-11); the
   ruling had already fixed "about twice". The decay study measured the e-folding time of the start-up
   transient (28.5 to 30.2 s; `00runs/td-p4c-impl2-decay`, a
   development record, not of record). The factor was not tuned on a
   preview. The first version of the driver kept the landed settle for the
   ladder's 1 rad/s runs, on the reading that the linear transient
   cancels in `E_k`; that reading failed (19.8), and the ladder's
   1 rad/s runs now take the same window.

The plan is the one of 19.1 under both rulings: 126 linear runs (108 at
N = 256 and 512, 18 at N = 1024), 189 ladder runs, 315 in all.

### 19.3 Criteria

A value exactly at its bound passes. The bounds are P1's and P4a's, not
new ones.

1. V-I1r, every run of the linear series (the 126 `vlin` runs; the 9
   `vlad__*__lin` runs are reported, not judged):
   `relmax(K_alt, K_disc) <= 1e-6` over the
   detectors with `|K_disc| >= 1e-9 x floor` (P2's rule of section 12;
   `K_alt` is the gain refitted with the `(-1)^k` column).
2. V-L1r, every (case, form, omega): at N = 512 at 0.1 and 1 rad/s and
   at N = 1024 at 10 rad/s, `relmax(K, K_FV) <= 2e-4`; and the order
   ratio of the two finest meshes (`e256/e512`; at 10 rad/s `e512/e1024`)
   in [3.5, 4.5] where the finer error is `>= 10 e_I1`, else reported as
   "order below resolution" (P2's order rule, `e_I1` on `K` of the
   coarser run). At 10 rad/s `e512` and the 256/512 ratio are reported.
3. V-N1r, every (case, omega), on the reference detector:
   `E_k = |(G(+a_k) + G(-a_k))/2 - G_lin|/|G_lin|`; for each consecutive
   pair with both `E` in [1e-7, 1e-2] and none of the four runs
   diverged or non-finite, `E_k/E_(k+1)` in [3.5, 4.5]. A (case, omega)
   without such a pair is "no judged pair", not a failure.
4. V-N1v (vacuity): at least 6 of the 9 (case, omega) have a judged
   pair; otherwise `velocity-summary` exits 1 and the run stops for the
   owner.
5. R-P2: `linear`, `ladder` and `summary` unchanged.

Reported, not judged: `E_k` of every detector; the odd part
`|(G(+a_k) - G(-a_k))/2|/|G_lin|` and its value per `a_k`, with the D8
fit and with the D8 basis plus `cos 2wt`, `sin 2wt` refitted on the
stored samples (section 18.5, REV-4846d65-01); the diverged runs with
`k`, sign and `max|dy/y0|`; the quantity of V-E1,
`max|K(con_mod_k0) - K(adv_mod_k0)|/max|K(adv_mod_k0)|`, per (case,
omega, N); the runtimes. A diverged run (P2's rule, `max|dy/y0| > 1` on
the reference detector) and a non-finite ladder run are recorded and
never judged. Completeness is also required: a planned run without a
manifest, a run without a driver entry, or an incomplete chunk set
makes `velocity-summary` exit 1.

### 19.4 Chunk mode

`velocity --chunk i/N` runs the i-th of N contiguous blocks of the unit
list on a gateway worker, as `scripts/feedback_runs.py` does. The list
depends on the plan only: a merge of the nine (case, omega) groups
by each unit's relative position in its group (order C2 at 10, 1, 0.1
rad/s, then C3, then C4; a round robin only when the groups have equal
lengths), so that contiguous blocks carry similar cost. The first `U mod N` blocks have one
unit more; `N` above the unit count exits 2. A chunk is one process
pool of `NOISEDT_GW_PROCS` processes with `NOISEDT_GW_THREADS = 1`,
labeled by `NOISEDT_GW_WORKER_LABEL`; it refuses `--jobs` and
`--host-label`, and every process sets the six thread variables to 1.
A run is refused when `msrnoise` is imported from outside the tree.

Each run is `result.npz` (uncompressed, numeric members only) and
`manifest.json`. The manifest holds the plan fields, the case sha256,
the commit and the script's sha256, and no host, time, wall time,
environment or computed value, so a chunk's outputs depend on the
commit, the units and the kernel only (the gateway compares them
bitwise). Host label, wall times, environment and tracebacks go to the
driver record (`chunk-driver.json`, else `driver-<UTC>-<pid>.json`).
Members: `K`, `t`, `y`, `y0`, `dt`, `m`, `t_s` for every run; `K_alt`,
`K_disc`, `K_FV` and `floor` for linear runs (`K_FV` is
`flowing.solve_coupled` of the rebuilt base system at the true omega
with the run's own `velocity_source`); `max_abs_dy_y0`, `diverged`,
`min_dt`, `max_dt`, `loop_time_min` and `loop_time_max` for nonlinear
ladder runs. The ladder's linear run also stores `K_alt` and `K_disc`.
A non-finite result is a manifest of status `nonfinite` with no array.

### 19.5 Overlap tolerance (OQ-25)

`velocity-tolerance-spec --out FILE` writes the spec the overlap is
compared with, fixed here before any chunk: relative 1e-9 for `K`,
`K_alt`, `K_disc`, `K_FV`, `floor`, `y0` and `max_abs_dy_y0`; relative
1e-13 for `t`, `dt`, `t_s`, `min_dt`, `max_dt` and the loop times;
`y` reported; `m`, `diverged` and any other key equal. The file holds
`format` = `noisedt-gw-tolerance/1`, `record`, `note`, `default`, and
`keys`, and `helpers/noisedt_gw/pytest_job.py` (`load_tolerance_spec`)
loads it. It carries no `schema` key, unlike the file the tool wrote for
the run of record (`tolerance.json`, refused for it; 19.9, item 6).
The bytes are deterministic and the command prints the sha256. It
exits 2 when the spec misses a member the driver writes. The overlap
chunk is repeated on a c02 worker (`--overlap-sites c02,owl`), where
the SIMD dispatch of numpy differs, so bit-for-bit agreement of the
outline is not asked.
Such an overlap shares with the chunk glibc 2.34, the Python environment
and its wheels, the Python patch release, and the NFS home, so it does
not expose a defect confined to those (gateway README, "Overlap on a c02
worker (P5c)"). No bound changes.

### 19.6 Judgment calls

1. Each (case, omega) group mixes its linear runs (18 at 10 rad/s, 12 at 1 and
   0.1 rad/s) evenly among its 21 ladder runs, so that each third of the unit list holds the same
   number of units of every group.
2. `--only` is allowed with `--chunk` (it selects the units whose blocks
   are taken).
3. A non-finite ladder run is recorded and never judged, as a diverged
   run is; a non-finite linear run fails V-I1r.
4. `e_I1` of the order rule is taken on `K`, as P2 does; V-I1r itself is
   judged on `K_alt`.
5. `K_FV` is built from the rebuilt `fv_critical` system, not the
   case's own.
6. Driver entries are cut to about 2.8 KB, so that a chunk's driver
   record stays under the 1 MiB the gateway reads.
7. V-I1r is judged on the linear series only (the `vlin` runs); the
   ladder's linear runs are reported (REV-b0f139a-01). Their `e_I1`
   equals that of the matching `vlin` run at N = 256 at 0.1 and 10
   rad/s only in the P4c-r run of record. At 1 rad/s the `vlin` runs fit
   on `[2 t_s, 2 t_s + 10 T]` and the ladder's linear run kept the landed
   window: on C2, `vlad__C2__w1__lin` gave e_I1 8.656e-7 and
   `vlin__C2__adv_mod_k0__w1__N256` gave 9.149e-11 (owl, an independent
   rerun). After the fix of 19.8 the ladder's 1 rad/s runs, linear run
   included, fit on the `vlin` window.
8. The N = 1024 runs are judged by V-I1r like the others.
9. The 1 rad/s window of 19.1 is a copy of the linear path of `gain`
   in the script (`src/` untouched), bitwise equal to
   `time_domain.gain` at a settle factor of 1.0.

### 19.7 Limits

- The tests of the judging arithmetic are a separate commit. The run of
  record is in 19.9.
- Only the flow-rate change is on the ladder; the other forms of section
  17 are linear runs only. The odd part is reported, not judged
  (section 18.5).

### 19.8 The P4c-r stop and the 1 rad/s ladder rerun (fix2)

Post-results decision, owner, 2026-11-20. This rule was not
preregistered; it follows a failed criterion of the run of record.

1. **The stop.** P4c-r (315 runs, 3 chunks; overlap chunk 0 on c02
   worker 12 with Haswell forced, within the spec of 19.5) passed V-I1r
   (126 of 126), V-L1r (54 of 54), the order ratios, V-N1v (9 of 9) and
   seven of nine V-N1r groups. V-N1r failed at 1 rad/s on C2 (pair
   ratios 3.085 and 1.871, k7 and k8) and C3 (3.305 and 1.944) against
   the band [3.5, 4.5] (card, entry of 2026-11-20; summary
   `00runs/time_domain/2026-11-20/p4-velocity-summary/summary.json`).
   Eleven runs diverged and are recorded.
2. **The likely cause** (inferred from stored data only). At 1 rad/s
   `E_k` leveled off at every amplitude instead of falling as `a^2`. A
   complex fit `D_k = c a_k^2 + f` on k = 4..9 at the reference detector
   (verifier's fit, review r1) gives a floor `|f|` of about 3.9e-7 (C2)
   and 3.5e-7 (C3). The 1 rad/s ladder had kept the landed settle time,
   as the judgment call of 19.2 said it could. The fluid-clock runs
   sample from `t0 = 260.024 s` (C2, C3; C4 from 900.024 s), while
   `G_lin` samples from 260.0 s, so the start-up transient, a linear
   effect, probably does not cancel in `E_k`. The same fit on the later
   window gives about 5.0e-8 and 5.6e-8: the floor drops by a factor of
   about 7, not by the e^-9 that the 29 s e-folding time would give, so
   the transient explains it only in part and a floor of about 5e-8
   remains. It lies below the 1e-7 judging cutoff and nudges the last
   pair to 3.93.
3. **The ruling,** "Rerun 1 rad/s ladder at 2x settle". Original: the
   ladder's 1 rad/s runs at the landed settle time, fit window
   `[t_s, t_s + 10 T]`. Decision: the 63 runs (C2-C4, 1 rad/s, 21 per
   case) fit on `[2 t_s, 2 t_s + 10 T]`, the window of the V-I1r ruling
   of 19.2, aligned with that of `G_lin`; the V-N1r band [3.5, 4.5] is
   unchanged. Declined: judging V-N1r only above a floor at 1 rad/s, and
   reporting 1 rad/s V-N1r without judging it. The 252 other runs of
   record stand and are not rerun; unit ids and their order are
   unchanged.
4. **The merged summary.** `velocity-summary` takes `--rerun-runs`
   (directories of the rerun) and `--rerun-chunk-records`. The 63 ids
   come from the rerun directories only (an absent one is missing, never
   filled from `--runs`); every other id comes only from `--runs`; a
   rerun directory holding any other id is refused (exit 2). The
   superseded runs of P4c-r are listed with their hashes.
   `summary.json` carries an `assembly` block: the rule, each unit's
   origin (`kept` or `new`), its manifest and npz sha256, the superseded
   runs, the input paths and one `digest` over the units. Completeness
   counts the chunk records per set (315 units for the kept chunks, 63
   for the rerun). A run whose settle factor differs from the plan
   fails completeness, so the old record alone, judged without the
   rerun, now fails on its 63 ladder units.
5. **Observation.** In development runs under the new window (not of
   record), `E_k` at 1 rad/s rises relative to the old window and still
   scales as `a^2`: E_0 by a factor of 1.896 (C2) and 1.897 (C3), close
   to the ratio of the window centers, 551.4/291.4 = 1.892; C4 by 1.47
   at k0, 1.79 at k1, and about 1.95 from k3 on (window centers, 1.966).
   This agrees with the `a^2` secular growth of the even part described
   in 18.5, item 3: the window is later, so the growth is larger.

The rerun and its merged summary are in 19.9.

### 19.9 Run of record (P4c-r and the rerun P4c-r2)

Record paths are relative to `00runs/`; sha256 values are abbreviated
to 8 hexadecimal digits (full values in the files cited). Values come
from the summaries and gather records named here, and from the card
entries of 2026-11-20 and 2026-11-21 for items marked "card".

1. **The first run (P4c-r).** Map `td-p4c-vel-2026-11-20` (map sha256
   c12407ef), 315 units in 3 chunks, produced by script blob
   `0940a691` at master `2ec05de`, with the tolerance spec of item 6.
   The chunks ran on c01 workers 6, 7, and 8 (card; the summary's
   `host_labels`), kernel probed Haswell. The overlap, chunk 0, ran on
   c02 worker 12 with Haswell forced and passed the spec of 19.5: the
   largest relative differences are 4.23e-11 for `K`, 3.63e-11 for
   `max_abs_dy_y0` and (reported, not judged) 5.38e-11 for `y`;
   `K_FV`, `K_alt`, `K_disc`, `floor`, `y0`, the times, and `m` agree to
   0.0. The gather
   `td-p4c-vel-2026-11-20-gathered-c02/gather.json` (sha256 d7c21860)
   is complete, with 0 leaks. Its summary
   `time_domain/2026-11-20/p4-velocity-summary/summary.json` (sha256
   6744215e) exits 1, `stop_for_owner` false: V-N1r fails at 1 rad/s on
   C2 (k7 3.085, k8 1.871) and C3 (k7 3.305, k8 1.944) against
   [3.5, 4.5]. Its other verdicts are those of item 4.
2. **The stop and the ruling.** The cause and the owner's ruling of
   2026-11-20, "Rerun 1 rad/s ladder at 2x settle", are in 19.8; the
   252 other runs stand.
3. **The rerun (P4c-r2).** The 63 units `vlad__*__w1__*` were rerun from
   master `b1fb6c7` (tree 4cb1760e; scripts identical to `3416533`,
   card). Map `td-p4c-vel-r2-2026-11-21` (map sha256 a96fbd3a), 3
   chunks of 21 on c01 workers 9, 10, and 11, kernel probed Haswell.
   The overlap, chunk 1, ran on c02 worker 17 with Haswell forced and
   passed the same spec: `K` differs by at most 8.97e-13 relative,
   `max_abs_dy_y0` by 1.08e-11, `y` (reported) by 1.52e-11, all other
   keys by 0.0. The gather
   `td-p4c-vel-r2-2026-11-21-gathered-c02/gather.json` (sha256
   a5e2a8dc) is complete, with 0 leaks. The outputs are
   `time_domain/2026-11-21/p4-velocity-r2/` (126 files).
4. **The merged summary of record.**
   `time_domain/2026-11-21/p4-velocity-summary-r2/summary.json` (sha256
   fe524b2e, written 2026-11-21 05:48 UTC) exits 0 with
   `judged_pass` true. Its `assembly` block counts 252 kept and 63 new
   units, with 63 superseded runs listed with their hashes, and its
   digest is 208a94ab. Every unit of 315 is present, with no missing,
   unexpected, non-finite or erroring run. The verdicts:
   - V-N1r, 9 of 9 groups pass. The judged pairs, with their ratio
     ranges against [3.5, 4.5]: C2, 0.1 rad/s, 6 pairs, 4.000-4.020;
     C2, 1 rad/s, 7 pairs, 3.934-4.014; C2, 10 rad/s, 6 pairs,
     3.888-4.019; C3, 0.1 rad/s, 6 pairs, 4.000-4.021; C3, 1 rad/s,
     7 pairs, 3.925-4.014; C3, 10 rad/s, 6 pairs, 3.907-4.026; C4,
     0.1 rad/s, 2 pairs, 4.001-4.004; C4, 1 rad/s, 5 pairs,
     3.991-4.003; C4, 10 rad/s, 7 pairs, 3.890-4.002. The 1 rad/s
     groups of the stop (C2, C3) now read 3.934 and 3.925 at their
     lowest pair.
   - V-I1r, 126 of 126 runs pass the bound 1e-6; the worst error is
     1.32e-7 (`vlin__C2__adv_mod_kw__w10__N256`).
   - V-L1r, 54 of 54 pass the bound 2e-4; the worst error is 7.39e-5
     (C2, `con_mod_kw`, 1 rad/s, N = 512); at 10 rad/s, judged at
     N = 1024, the C4 `adv_mod_kw` error is 5.77e-5. The 54 order
     ratios lie in 3.992-4.014, inside [3.5, 4.5].
   - V-N1v, 9 of 9 groups have a judged pair (6 are required).
   - Eleven runs diverged and are recorded, never judged (owner
     2026-10-27, "Record as model response"): C2 k0 neg and C3 k0 pos
     and neg at 0.1 rad/s (max |dy/y0| 1.02-1.06), and C4 at
     0.1 rad/s k0 (4.8e16, 1.1e17), k1 (2.4e5, 3.1e5), k2 (36.3, 39.1),
     and k3 (1.82, 1.87), both signs each. They are the same 11 as in
     the first run.
5. **Bitwise equality with the preview** (card). The 63 rerun
   `result.npz` files are bitwise equal to the fix2 development
   preview, which was not of record.
6. **Judgment call on the tolerance spec.** The spec written by
   `velocity-tolerance-spec` (`time_domain/2026-11-20/p4c-tolerance/
   tolerance.json`) carries a top-level `schema` key that the gateway
   refuses, as in P3c. The first run therefore used
   `tolerance-v2.json` (sha256 2916aa1d; its note names the original
   `tolerance.json`, sha256 50285983), in which the `schema` key moved
   into the note; the comparison rules of 19.5 are
   unchanged, and both gathers record this sha256. This was a
   decision made while running the record (card, 2026-11-20), not an
   owner ruling, and it changes no bound.

7. **The ladder `E_k` and halving ratios** (reference detector: `ref`
   for C2 and C4, `fast` for C3; `summary.json`, `V_N1r[]`). `E_k` for
   k = 0 to 9 and, below it, the ratio `E_k/E_(k+1)` of each judged pair
   (k = 0 to 8; "-" where the pair is outside [1e-7, 1e-2] or contains a
   diverged run). All values are of record, none of a preview.

   | Case, omega (rad/s) | k=0 | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 | k=9 |
   | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
   | C2, 0.1 `E_k` | 9.17e-1 | 1.53e-1 | 3.51e-2 | 8.59e-3 | 2.14e-3 | 5.33e-4 | 1.33e-4 | 3.33e-5 | 8.33e-6 | 2.08e-6 |
   | C2, 0.1 ratio | - | - | - | 4.020 | 4.005 | 4.001 | 4.000 | 4.000 | 4.000 |  |
   | C2, 1 `E_k` | 8.50e-2 | 2.04e-2 | 5.04e-3 | 1.26e-3 | 3.13e-4 | 7.84e-5 | 1.97e-5 | 4.94e-6 | 1.25e-6 | 3.17e-7 |
   | C2, 1 ratio | - | - | 4.014 | 4.005 | 3.997 | 3.983 | 3.983 | 3.966 | 3.934 |  |
   | C2, 10 `E_k` | 6.11e-4 | 1.57e-4 | 3.95e-5 | 9.91e-6 | 2.48e-6 | 6.20e-7 | 1.54e-7 | 3.83e-8 | 9.54e-9 | 2.73e-9 |
   | C2, 10 ratio | 3.888 | 3.973 | 3.991 | 3.997 | 3.996 | 4.019 | - | - | - |  |
   | C3, 0.1 `E_k` | 9.39e-1 | 1.56e-1 | 3.57e-2 | 8.74e-3 | 2.17e-3 | 5.43e-4 | 1.36e-4 | 3.39e-5 | 8.48e-6 | 2.12e-6 |
   | C3, 0.1 ratio | - | - | - | 4.021 | 4.005 | 4.001 | 4.000 | 4.000 | 4.000 |  |
   | C3, 1 `E_k` | 8.62e-2 | 2.06e-2 | 5.09e-3 | 1.27e-3 | 3.17e-4 | 7.93e-5 | 1.99e-5 | 5.00e-6 | 1.26e-6 | 3.22e-7 |
   | C3, 1 ratio | - | - | 4.014 | 4.005 | 3.996 | 3.982 | 3.981 | 3.962 | 3.925 |  |
   | C3, 10 `E_k` | 5.86e-4 | 1.50e-4 | 3.77e-5 | 9.44e-6 | 2.37e-6 | 5.88e-7 | 1.48e-7 | 3.76e-8 | 1.00e-8 | 3.12e-9 |
   | C3, 10 ratio | 3.907 | 3.975 | 3.996 | 3.990 | 4.026 | 3.978 | - | - | - |  |
   | C4, 0.1 `E_k` | 2.22e+15 | 3.11e+4 | 1.38e+1 | 9.77e-1 | 1.86e-1 | 4.37e-2 | 1.07e-2 | 2.68e-3 | 6.68e-4 | 1.67e-4 |
   | C4, 0.1 ratio | - | - | - | - | - | - | - | 4.004 | 4.001 |  |
   | C4, 1 `E_k` | 7.58e-1 | 3.06e-1 | 8.78e-2 | 2.27e-2 | 5.74e-3 | 1.44e-3 | 3.60e-4 | 8.99e-5 | 2.25e-5 | 5.61e-6 |
   | C4, 1 ratio | - | - | - | - | 3.991 | 3.998 | 4.000 | 4.001 | 4.003 |  |
   | C4, 10 `E_k` | 3.55e-3 | 9.13e-4 | 2.29e-4 | 5.75e-5 | 1.44e-5 | 3.59e-6 | 8.97e-7 | 2.26e-7 | 5.69e-8 | 1.44e-8 |
   | C4, 10 ratio | 3.890 | 3.976 | 3.994 | 4.000 | 4.000 | 4.002 | 3.969 | - | - |  |

   The `E_k` of C4 at 0.1 rad/s, k0 to k3, belong to the diverged runs
   of item 4 and are shown as recorded.
8. **The odd part, with both fits** (`ladder_readings[]`, reference
   detector, `O_k/a_k`; reported, not judged). For each case, the D8 fit
   and the D8 fit with the 2 omega columns; ranges over the non-diverged
   k, at 0.1, 1, and 10 rad/s.
   - C2: D8 3.8e-3 to 5.2e-3, 1.2e-4 to 2.7e-4, 4.7e-5 to 4.8e-5;
     D8 + 2 omega 2.3e-8 to 1.7e-3, 5.0e-9 to 3.1e-5, 3.2e-8 to 2.4e-7.
   - C3: D8 4.0e-3 to 5.5e-3, 6.2e-6 to 1.6e-4, 7.3e-5 to 7.4e-5;
     D8 + 2 omega 2.7e-8 to 1.8e-3, 9.3e-9 to 4.1e-5, 4.3e-8 to 2.7e-7.
   - C4: D8 9.5e-3 to 1.0e-2, 2.5e-5 to 8.8e-5, 1.8e-6 to 2.3e-6;
     D8 + 2 omega 3.4e-6 to 2.7e-3, 4.5e-8 to 1.3e-4, 4.1e-10 to 4.3e-7.

   The independent check of the record (the review named below) refit
   the odd parts with its own code: the D8 values agree to 2.6e-7; the
   2 omega fit differs by up to 6.9e-4 relative, only where the odd part
   is at most 1.4e-9 of `G` (cancellation roundoff).
9. **V-E1 and the runtimes.** The V-E1 quantity (`V_E1_quantity`, 21
   values, one per (case, omega, N) of the linear runs) lies between
   2.59e-14 and 1.02e-12. The worst of the 20 nonlinear ladder runs of
   each (case, omega), in seconds (`runtimes[]`, series `vlad`):

   | Case | 0.1 rad/s | 1 rad/s | 10 rad/s |
   | --- | --- | --- | --- |
   | C2 | 3.3 | 16.4 | 64.5 |
   | C3 | 5.2 | 22.2 | 100.8 |
   | C4 | 3.9 | 45.9 | 184.4 |

The bitwise equality of item 5 was also checked independently, by the
review `.collab/reviews/2026-11-21-td-p4c-r-claude__claude-opus-5-5-r1.md`:
all 63 rerun `result.npz` files equal the files of
`00runs/td-p4c-fix2-preview/outputs/` bit for bit, and the manifests
differ only in `commit` (`e043c84` against `b1fb6c7`, same
`script_sha256` 8c8211bd).
